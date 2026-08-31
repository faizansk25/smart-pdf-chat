"""
Smart PDF Chat with Knowledge Graph
=====================================
Graph-enhanced RAG for deeper document understanding.

Based on Microsoft's GraphRAG (2024) and Knowledge Graph RAG (2025).
"""

import streamlit as st
import os
from dotenv import load_dotenv

from core.pdf_processor import PDFProcessor
from core.entity_extractor import EntityExtractor
from core.knowledge_graph import KnowledgeGraphBuilder
from core.vector_store import VectorStore
from core.hybrid_chain import HybridRAGChain

load_dotenv()

st.set_page_config(page_title="🕸️ Smart PDF Chat", page_icon="🕸️", layout="wide")

st.markdown("""
<style>
    .stApp { max-width: 1200px; margin: 0 auto; }
    .entity-tag { display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; margin: 2px; }
    .tag-person { background: #DBEAFE; color: #1E40AF; }
    .tag-org { background: #D1FAE5; color: #065F46; }
    .tag-concept { background: #F3E8FF; color: #7C3AED; }
    .tag-date { background: #FEF3C7; color: #92400E; }
</style>
""", unsafe_allow_html=True)


def init_session():
    defaults = {
        "messages": [],
        "pdfs_processed": False,
        "graph_builder": None,
        "vector_store": None,
        "entities": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main():
    init_session()

    st.markdown("# 🕸️ Smart PDF Chat with Knowledge Graph")
    st.markdown("*Build knowledge graphs from PDFs and chat with deep understanding*")

    # Sidebar
    with st.sidebar:
        st.markdown("## 📄 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files and not st.session_state.pdfs_processed:
            process_documents(uploaded_files)

        if st.session_state.pdfs_processed:
            st.success(f"✅ {len(uploaded_files)} documents loaded")

            # Entity stats
            entities = st.session_state.entities
            st.markdown("### 🧠 Extracted Entities")
            st.metric("Total Entities", len(entities))

            # Show entity types
            entity_types = {}
            for e in entities:
                t = e.get("label", "UNKNOWN")
                entity_types[t] = entity_types.get(t, 0) + 1

            for etype, count in sorted(entity_types.items()):
                st.markdown(f"- **{etype}**: {count}")

            # Show graph stats
            if st.session_state.graph_builder:
                stats = st.session_state.graph_builder.get_stats()
                st.markdown("### 🕸️ Knowledge Graph")
                st.metric("Nodes", stats["nodes"])
                st.metric("Edges", stats["edges"])
                st.metric("Communities", stats["communities"])

    # Main area
    tab1, tab2 = st.tabs(["💬 Chat", "🕸️ Knowledge Graph"])

    with tab1:
        render_chat()

    with tab2:
        render_graph_viz()


def process_documents(uploaded_files):
    """Process PDFs through entity extraction and graph building."""
    with st.status("Building knowledge graph...", expanded=True) as status:
        # Extract text
        st.write("📝 Extracting text...")
        processor = PDFProcessor()
        all_chunks = []
        for f in uploaded_files:
            chunks, _ = processor.process_pdf(f)
            all_chunks.extend(chunks)

        # Extract entities
        st.write("🧠 Extracting entities...")
        extractor = EntityExtractor()
        all_entities = []
        for chunk in all_chunks:
            entities = extractor.extract(chunk["content"])
            all_entities.extend(entities)

        # Build knowledge graph
        st.write("🕸️ Building knowledge graph...")
        graph_builder = KnowledgeGraphBuilder()
        graph_builder.build_from_entities(all_entities)

        # Create vector store
        st.write("🔍 Creating vector index...")
        vector_store = VectorStore()
        vector_store.create_index(all_chunks)

        # Store in session
        st.session_state.graph_builder = graph_builder
        st.session_state.vector_store = vector_store
        st.session_state.entities = all_entities
        st.session_state.pdfs_processed = True

        status.update(label="✅ Knowledge graph built!", state="complete")


def render_chat():
    """Render the chat interface with graph-enhanced answers."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about the documents..."):
        if not st.session_state.pdfs_processed:
            st.warning("⚠️ Upload PDFs first!")
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching vectors + traversing graph..."):
                chain = HybridRAGChain(
                    vector_store=st.session_state.vector_store,
                    graph_builder=st.session_state.graph_builder,
                )
                response = chain.answer(prompt)
                st.markdown(response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
            })


def render_graph_viz():
    """Render knowledge graph visualization."""
    if not st.session_state.graph_builder:
        st.info("Upload PDFs to build a knowledge graph!")
        return

    st.markdown("### 🕸️ Document Knowledge Graph")

    graph = st.session_state.graph_builder.graph

    # Export for visualization
    if len(graph.nodes) > 0:
        # Show graph as network
        import networkx as nx

        st.markdown(f"**{len(graph.nodes)} entities** connected by **{len(graph.edges)} relationships**")

        # Community visualization
        communities = st.session_state.graph_builder.get_communities()
        if communities:
            st.markdown("### 🏘️ Entity Communities")
            for i, community in enumerate(communities[:5]):
                with st.expander(f"Community {i+1} ({len(community)} entities)"):
                    for entity in community:
                        st.markdown(f"- {entity}")

        # Top connected entities
        st.markdown("### 🔑 Key Entities (by connections)")
        degree_centrality = nx.degree_centrality(graph)
        top_entities = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:15]

        for entity, centrality in top_entities:
            st.markdown(f"- **{entity}** (centrality: {centrality:.3f})")
    else:
        st.info("No entities extracted yet. Process some PDFs!")


if __name__ == "__main__":
    main()
