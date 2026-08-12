import csv
import io
import json
import uuid
from typing import List

import torch
import numpy as np
from neo4j import GraphDatabase
from transformers import AutoModel, AutoTokenizer

from config import settings
from schema import ExtractedGraphData


class LocalHuggingFaceEmbeddings:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def embed_query(self, text: str) -> List[float]:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state
            attention_mask = inputs["attention_mask"].unsqueeze(-1).expand_as(embeddings).float()
            summed = torch.sum(embeddings * attention_mask, dim=1)
            counts = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            pooled = summed / counts

        return pooled[0].cpu().tolist()


class KnowledgeSystem:
    def __init__(self):
        self.neo4j_driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
        # In-memory vector store and graph triple store when external databases are unavailable
        self._local_vector_store = []  # list of {'id': str, 'vector': np.ndarray, 'payload': dict}
        self._local_graph_triples = []  # list of str triples: "(source)-[relation]->(target)"
        self.embeddings = LocalHuggingFaceEmbeddings(settings.EMBEDDING_MODEL)

    def _text_from_uploaded_file(self, uploaded_file) -> List[str]:
        # Ensure we read from the start of the uploaded file
        try:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
        except Exception:
            pass

        content = uploaded_file.read()
        size = len(content) if content is not None else 0
        fname = getattr(uploaded_file, "name", "<unknown>")
        print(f"Debug: uploaded file={fname} size={size}")

        if isinstance(content, bytes):
            try:
                text = content.decode("utf-8", errors="replace")
            except Exception:
                text = content.decode("latin-1", errors="replace")
        else:
            text = str(content)

        lower_name = uploaded_file.name.lower()

        if lower_name.endswith(".csv"):
            rows = []
            reader = csv.DictReader(io.StringIO(text))
            for idx, row in enumerate(reader, 1):
                rows.append(f"Row {idx}: {json.dumps(row, ensure_ascii=False)}")
            return rows if rows else [text]

        if lower_name.endswith(".json"):
            try:
                data = json.loads(text)
                if isinstance(data, list):
                    return [json.dumps(item, ensure_ascii=False) for item in data]
                return [json.dumps(data, ensure_ascii=False)]
            except json.JSONDecodeError:
                return [text]

        return [text.strip()] if text.strip() else []

    def index_uploaded_files(self, uploaded_files) -> int:
        documents = []
        for uploaded_file in uploaded_files or []:
            chunks = self._text_from_uploaded_file(uploaded_file)
            for chunk in chunks:
                if chunk.strip():
                    documents.append({
                        "source": uploaded_file.name,
                        "text": chunk,
                    })

        if not documents:
            return 0

        points = []
        for item in documents:
            vector = self.embeddings.embed_query(item["text"])
            points.append({
                "id": str(uuid.uuid4()),
                "vector": vector,
                "payload": {
                    "text": item["text"],
                    "source": item["source"],
                    "type": "uploaded_document",
                },
            })

        # Also extract biomedical graph triples and insert into Neo4j / local graph store
        try:
            from agents import llm
            from schema import ExtractedGraphData
            extractor = llm.with_structured_output(ExtractedGraphData)
            sample_text = "\n".join([item["text"] for item in documents[:5]])[:2000]
            graph_data = extractor.invoke(f"Extract biomedical entities and relationships from this text:\n{sample_text}")
            self.insert_graph_nodes(graph_data)
            print(f"Info: Inserted {len(graph_data.entities)} entities and {len(graph_data.relationships)} relationships into Knowledge Graph.")
        except Exception as ge:
            print(f"Warning: Knowledge Graph extraction skipped or failed: {ge}")

        # Store vectors locally in-memory so the app works without an external vector database
        for p in points:
            vec = np.array(p["vector"], dtype=float)
            self._local_vector_store.append({
                "id": p["id"],
                "vector": vec,
                "payload": p["payload"],
            })

        print(f"Info: Stored {len(points)} vectors in local in-memory store.")
        return len(points)

    def insert_graph_nodes(self, graph_data: ExtractedGraphData):
        """Inserts biomedical entities and relationships into Neo4j Knowledge Graph and local fallback graph."""
        # Always store in local in-memory graph store as a fallback
        for rel in graph_data.relationships:
            triple = f"({rel['source']})-[{rel['relation']}]->({rel['target']})"
            if triple not in self._local_graph_triples:
                self._local_graph_triples.append(triple)

        try:
            with self.neo4j_driver.session() as session:
                for entity in graph_data.entities:
                    query = f"MERGE (e:{entity.category.upper()} {{name: $name}})"
                    session.run(query, name=entity.name)

                for rel in graph_data.relationships:
                    query = """
                    MATCH (a {name: $source}), (b {name: $target})
                    MERGE (a)-[r:RELATION {type: $relation_type}]->(b)
                    """
                    session.run(
                        query, 
                        source=rel["source"], 
                        target=rel["target"], 
                        relation_type=rel["relation"]
                    )
        except Exception as e:
            print(f"Info: Neo4j insertion skipped/unavailable ({e}). Saved {len(graph_data.relationships)} triples to in-memory graph store.")

    def query_graph(self, entity_names: List[str]) -> List[str]:
        """Queries 2-hop neighborhood in Knowledge Graph or in-memory graph fallback."""
        context = []
        try:
            with self.neo4j_driver.session() as session:
                cypher = """
                MATCH (e)-[r]-(neighbor)
                WHERE any(name IN $entity_names WHERE toLower(e.name) CONTAINS toLower(name) OR toLower(name) CONTAINS toLower(e.name))
                RETURN e.name AS source, coalesce(r.type, type(r)) AS relation, neighbor.name AS target
                LIMIT 25
                """
                result = session.run(cypher, entity_names=entity_names)
                for record in result:
                    context.append(f"({record['source']})-[{record['relation']}]->({record['target']})")

                if not context:
                    fallback_cypher = """
                    MATCH (a)-[r]->(b)
                    RETURN a.name AS source, coalesce(r.type, type(r)) AS relation, b.name AS target
                    LIMIT 15
                    """
                    result = session.run(fallback_cypher)
                    for record in result:
                        context.append(f"({record['source']})-[{record['relation']}]->({record['target']})")
        except Exception:
            pass

        # Fallback to local in-memory graph store if Neo4j returned no triples or was offline
        if not context and self._local_graph_triples:
            matched = []
            for t in self._local_graph_triples:
                if any(name.lower() in t.lower() for name in entity_names):
                    matched.append(t)
            context = matched[:25] if matched else self._local_graph_triples[:15]

        return context

    def vector_search(self, query: str, top_k: int = 5) -> List[str]:
        """Executes dense vector similarity search."""
        try:
            query_vector = self.embeddings.embed_query(query)
            if not self._local_vector_store:
                print("Info: No local vectors available for search.")
                return []

            qv = np.array(query_vector, dtype=float)
            qv_norm = qv / (np.linalg.norm(qv) + 1e-12)
            scores = []
            for item in self._local_vector_store:
                vec = item["vector"]
                vnorm = vec / (np.linalg.norm(vec) + 1e-12)
                score = float(np.dot(qv_norm, vnorm))
                scores.append((score, item))

            scores.sort(key=lambda x: x[0], reverse=True)
            return [it[1]["payload"].get("text") for it in scores[:top_k] if it[1]["payload"].get("text")]
        except Exception as e:
            print(f"Vector search error: {e}")
            return []

knowledge_system = KnowledgeSystem()