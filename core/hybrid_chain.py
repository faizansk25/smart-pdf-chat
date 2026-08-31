"""Hybrid RAG Chain — Combine vector search with knowledge graph traversal."""

from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

from core.vector_store import VectorStore
from core.knowledge_graph import KnowledgeGraphBuilder


class HybridRAGChain:
    """
    Hybrid retrieval chain that combines:
    1. Vector similarity search for relevant text chunks
    2. Knowledge graph traversal for entity relationships
    """

    def __init__(self, vector_store: VectorStore, graph_builder: KnowledgeGraphBuilder):
        self.vector_store = vector_store
        self.graph_builder = graph_builder
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self._system_prompt()),
            ("human", "{question}\n\nRetrieved context:\n{context}\n\nGraph context:\n{graph_context}"),
        ])

    def _system_prompt(self) -> str:
        return """You are a document analysis expert with access to both text
content and a knowledge graph of entities and relationships.

You have two sources of information:
1. **Text chunks** — Relevant passages from the documents
2. **Knowledge graph** — Entities (people, orgs, concepts) and their relationships

Use BOTH sources to provide comprehensive answers:
- Use text chunks for detailed explanations and quotes
- Use graph context for understanding relationships between entities
- If the graph shows connections the text doesn't mention, highlight them
- Always cite which source your information comes from

Be specific, thorough, and cite your sources."""

    def answer(self, question: str) -> str:
        """Answer using hybrid retrieval."""
        # Vector search
        text_results = self.vector_store.search(query=question, k=5)
        context = "\n\n".join(
            f"[Page {r.get('metadata', {}).get('page', '?')}] {r['content']}"
            for r in text_results
        )

        # Graph search
        graph_entities = self.graph_builder.get_entity_context(question)
        graph_context = self._format_graph_context(graph_entities)

        # Generate answer
        chain = self.prompt | self.llm
        response = chain.invoke({
            "question": question,
            "context": context or "No relevant text found.",
            "graph_context": graph_context or "No relevant entities found.",
        })

        return response.content

    def _format_graph_context(self, entities) -> str:
        """Format graph entities for context."""
        if not entities:
            return "No relevant entities found in the knowledge graph."

        parts = []
        for e in entities:
            part = f"**{e['entity']}** ({e['label']}, {e['connections'].__len__()} connections)"
            if e["connections"]:
                rels = ", ".join(
                    f"{c['name']} ({c['relation']})"
                    for c in e["connections"]
                )
                part += f"\n  Connected to: {rels}"
            parts.append(part)

        return "\n".join(parts)
