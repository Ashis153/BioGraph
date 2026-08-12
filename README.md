# 🧬 BioGraph - Multi-Agent Graph-RAG Platform

An enterprise-grade, multi-agent Retrieval-Augmented Generation (RAG) platform designed for biopharma and scientific research[cite: 1, 2]. The platform combines **Neo4j Knowledge Graph triples** with **dense vector similarity search** using HuggingFace embeddings and Groq-powered Llama 3 models to deliver GxP-aligned, traceable responses to complex biomedical queries[cite: 1, 2, 3, 4].

---

## 🌟 Key Features

* **Multi-Agent Orchestration (LangGraph):** Autonomous workflow passing state between dedicated specialist agents[cite: 1, 8].
  * **Scientific Agent:** Extracts entities/relationships and queries both graph and vector stores[cite: 1].
  * **Self-Reflection Critic:** Inspects retrieved context and verifies relevance before answer synthesis[cite: 1].
  * **Synthesis Agent:** Generates GxP-aligned responses based on graph facts and unstructured context using Groq[cite: 1].
* **Hybrid Knowledge Base:**
  * **Knowledge Graph (Neo4j):** Resolves relational entity triples (e.g., `(DRUG)-[TARGETS]->(GENE)`)[cite: 1, 2, 4].
  * **Dense Vector Store:** Local in-memory vector database powered by HuggingFace embeddings (`text-embedding-3-large`) for unstructured documentation retrieval[cite: 2, 3, 4].
* **Multi-Modal Document Ingestion:** Supports `.txt`, `.md`, `.pdf`, `.csv`, and `.json` indexing with automatic entity extraction[cite: 2, 4].
* **Streamlit Interactive UI:** Real-time multi-agent execution status, explainability accordions for retrieved context, and multi-file document uploading.
* **Resilient Fallbacks:** Built-in local in-memory fallbacks for graph triples and vector searches if external databases are offline[cite: 4].

---

## 🏗️ System Architecture & Workflow

```text
                   +------------------------+
                   |    User Query (UI)     |
                   +-----------+------------+
                               |
                               v
                  +--------------------------+
                  |     Scientific Agent     |
                  | (Entity Extraction & RAG)|
                  +------------+-------------+
                               |
            +------------------+------------------+
            |                                     |
            v                                     v
   +-----------------+                   +-----------------+
   | Neo4j Graph DB  |                   | Local Vector    |
   | (2-Hop Triples) |                   | Store Search    |
   +--------+--------+                   +--------+--------+
            |                                     |
            +------------------+------------------+
                               |
                               v
                  +--------------------------+
                  |  Self-Reflection Critic  |
                  | (Verifies Context Quality|
                  +------------+-------------+
                               |
                               v
                  +--------------------------+
                  |     Synthesis Agent      |
                  |    (Groq / Llama 3.3)    |
                  +------------+-------------+
                               |
                               v
                   +------------------------+
                   | Final Answer & Sources |
                   +------------------------+


---

## 🛠️ Project Structure

```text
├── agents.py                 # Scientific, Critic, and Synthesis LangChain agent definitions
├── config.py                 # Environment configuration (Pydantic settings)
├── graph_vector_store.py     # KnowledgeSystem class handling Neo4j, Vector Store, & Embeddings
├── local_index_test.py       # Helper script for batch indexing local files
├── requirements.txt          # Project dependencies
├── schema.py                 # Pydantic data schemas and AgentState definitions
├── app.py                    # Streamlit web application frontend
└── workflow.py               # LangGraph multi-agent graph compilation
