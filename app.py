import time
import streamlit as st

from config import settings
from graph_vector_store import knowledge_system
from workflow import rag_agent_workflow


st.set_page_config(
    page_title="Biopharma Multi-Agent Graph-RAG Platform",
    page_icon="🧬",
    layout="wide",
)


def main() -> None:
    # Sidebar Configuration & Status
    st.sidebar.title("🧬 System Configuration")
    st.sidebar.success(f"**LLM Model:** {settings.GROQ_MODEL} (Groq)")
    st.sidebar.info("**Vector Store:** Local in-memory")
    st.sidebar.info("**Graph Database:** Neo4j")

    st.sidebar.subheader("📚 Upload Documents")
    unstructured_files = st.sidebar.file_uploader(
        "Unstructured files (.txt, .md, .pdf)",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    structured_files = st.sidebar.file_uploader(
        "Structured files (.csv, .json)",
        type=["csv", "json"],
        accept_multiple_files=True,
    )

    if st.sidebar.button("Index uploaded files"):
        uploaded_files = list(unstructured_files or []) + list(structured_files or [])
        if not uploaded_files:
            st.sidebar.warning("Please upload at least one document before indexing.")
        else:
            indexed_count = knowledge_system.index_uploaded_files(uploaded_files)
            if indexed_count:
                st.sidebar.success(f"Indexed {indexed_count} document chunks into the knowledge base.")
            else:
                st.sidebar.warning("No valid content was found in the uploaded files.")

    st.title("Enterprise Multi-Agent Graph-RAG System")
    st.caption("Powered by Groq Llama-3, LangGraph, local vector search, and Neo4j Knowledge Graph")

    # Initialize Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        st.info("Ask a clinical or scientific question to start the multi-agent workflow.")

    # Display previous conversation
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User Query Input
    if query := st.chat_input("Ask a clinical or scientific query (e.g., 'What are the drug targets for NSCLC?')..."):
        # Append user message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Process Query through LangGraph Workflow
        with st.chat_message("assistant"):
            with st.status("Executing Multi-Agent Workflow...", expanded=True) as status:
                st.write("🔍 **Scientific Agent:** Extracting entities & querying Neo4j and local vector store...")

                initial_state = {
                    "query": query,
                    "intent": "",
                    "graph_context": [],
                    "vector_context": [],
                    "structured_data": {},
                    "critique_passed": False,
                    "final_response": "",
                    "sources": [],
                }

                start_time = time.time()
                result_state = rag_agent_workflow.invoke(initial_state)
                elapsed_time = round(time.time() - start_time, 2)

                st.write("🛡️ **Self-Reflection Critic:** Context relevance verified.")
                st.write(f"⚡ **Synthesis Agent (Groq):** Generating answer ({elapsed_time}s)...")
                status.update(label=f"Query Processed in {elapsed_time}s", state="complete", expanded=False)

            # Main Answer Render
            final_answer = result_state["final_response"]
            st.markdown(final_answer)

            # Context Accordion for Explainability
            with st.expander("🔍 View Retrieved Multi-Modal Evidence"):
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Knowledge Graph Triples (Neo4j)")
                    if result_state["graph_context"]:
                        for item in result_state["graph_context"]:
                            st.code(item, language="cypher")
                    else:
                        st.info("No matching graph triples found.")

                with col2:
                    st.subheader("Vector Context Chunks")
                    if result_state["vector_context"]:
                        for idx, chunk in enumerate(result_state["vector_context"], 1):
                            st.text_area(f"Chunk #{idx}", chunk, height=100)
                    else:
                        st.info("No matching vector chunks found.")

            # Saving assistant response to session state
            st.session_state.messages.append({"role": "assistant", "content": final_answer})


if __name__ == "__main__":
    main()
