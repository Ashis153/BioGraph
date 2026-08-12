from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from schema import AgentState, ExtractedGraphData
from graph_vector_store import knowledge_system
from config import settings

llm = ChatGroq(
    groq_api_key=settings.GROQ_API_KEY,
    model_name=settings.GROQ_MODEL,
    temperature=0.1,
)


def scientific_agent(state: AgentState) -> AgentState:
    query = state["query"]
    extractor_llm = llm.with_structured_output(ExtractedGraphData)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract biomedical entities and relationships from the query."),
        ("human", "{query}"),
    ])

    try:
        extracted: ExtractedGraphData = (prompt | extractor_llm).invoke({"query": query})
        entity_names = [e.name for e in extracted.entities]
    except Exception:
        entity_names = []

    if not entity_names:
        # Fallback: extract key words (len >= 3) from query as entity search terms
        entity_names = [w.strip("?,.!") for w in query.split() if len(w.strip("?,.!")) >= 3]

    graph_results = knowledge_system.query_graph(entity_names)
    vector_results = knowledge_system.vector_search(query)

    state["graph_context"] = graph_results
    state["vector_context"] = vector_results
    return state


def self_reflection_critic(state: AgentState) -> AgentState:
    query = state["query"]
    # Truncate context to ~3000 chars to stay safely within Groq token window
    raw_context = "\n".join(state["graph_context"] + state["vector_context"])
    context = raw_context[:3000]

    critic_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a quality control agent. Determine if the retrieved context is sufficient to answer the biomedical query accurately."),
        ("human", "Query: {query}\n\nRetrieved Context:\n{context}\n\nIs this context sufficient? Reply strictly with 'YES' or 'NO'."),
    ])

    response = (critic_prompt | llm).invoke({"query": query, "context": context})
    state["critique_passed"] = "YES" in response.content.upper()
    return state


def synthesis_agent(state: AgentState) -> AgentState:
    query = state["query"]
    # Truncate contexts to ~3000 chars each to prevent Groq context length errors
    graph_ctx = "\n".join(state["graph_context"])[:3000]
    vector_ctx = "\n".join(state["vector_context"])[:3000]

    synthesis_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert biopharma AI assistant powered by Groq. Generate a precise, GxP-aligned answer based on the structured knowledge graph and unstructured documentation provided."),
        ("human", "Query: {query}\n\nKnowledge Graph Facts:\n{graph_ctx}\n\nUnstructured Vector Context:\n{vector_ctx}\n\nProvide response:"),
    ])

    res = (synthesis_prompt | llm).invoke({
        "query": query,
        "graph_ctx": graph_ctx if graph_ctx else "None found",
        "vector_ctx": vector_ctx if vector_ctx else "None found",
    })

    state["final_response"] = res.content
    return state
