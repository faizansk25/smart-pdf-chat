<div align="center">

# 🕸️ Smart PDF Chat with Knowledge Graph

### *Chat with your PDFs — powered by knowledge graphs for deeper understanding*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)](https://langchain.com)
[![NetworkX](https://img.shields.io/badge/NetworkX-Knowledge%20Graph-E05A2D?style=for-the-badge)](https://networkx.org)
[![Neo4j](https://img.shields.io/badge/Neo4j-Graph%20DB-008CC1?style=for-the-badge&logo=neo4j&logoColor=white)](https://neo4j.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

---

**Graph-enhanced RAG: Extract entities, build knowledge graphs, and traverse relationships for deeper document understanding**

</div>

---

## 📖 What is this?

Standard RAG retrieves chunks. This one **understands relationships**.

Inspired by *"Knowledge Graph Enhanced RAG"* (2025) and *"GraphRAG"* (Microsoft, 2024):

1. 📄 **Extracts text** from PDFs
2. 🧠 **Extracts entities** (people, organizations, concepts, dates)
3. 🔗 **Builds a knowledge graph** showing relationships
4. 💬 **Answers questions** by traversing the graph + vector search
5. 📊 **Visualizes** the document's knowledge structure

> **Why this matters:** Knowledge Graph RAG is one of the most promising advances in AI — Microsoft's GraphRAG paper (2024) showed massive improvements in answer quality for complex queries.

---

## 🎯 Key Features

| Feature | Description |
|---------|-------------|
| **Entity Extraction** | NER for people, orgs, concepts, dates |
| **Relationship Mapping** | Who works where, what caused what |
| **Graph Visualization** | Interactive network visualization |
| **Hybrid Search** | Vector similarity + graph traversal |
| **Community Detection** | Auto-groups related entities |
| **Multi-Document** | Build graphs from multiple PDFs |

---

## 🏗️ Architecture

```
┌──────────────┐
│ Upload PDFs  │
└──────┬───────┘
       │
┌──────▼───────┐     ┌─────────────────┐
│   Text       │────▶│  Entity         │
│   Extract    │     │  Extraction     │
└──────┬───────┘     │  (spaCy NER)    │
       │             └────────┬────────┘
       │                      │
       │             ┌────────▼────────┐
       │             │  Knowledge      │
       │             │  Graph Builder  │
       │             │  (NetworkX)     │
       │             └────────┬────────┘
       │                      │
┌──────▼───────┐     ┌────────▼────────┐
│  Vector      │     │  Graph          │
│  Store       │     │  Traversal      │
└──────┬───────┘     └────────┬────────┘
       │                      │
       └──────────┬───────────┘
                  │
         ┌────────▼────────┐
         │  Hybrid RAG     │
         │  Chain          │
         └────────┬────────┘
                  │
         ┌────────▼────────┐
         │  Answer with    │
         │  Graph Context  │
         └─────────────────┘
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/faizansk25/smart-pdf-chat.git
cd smart-pdf-chat
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add OPENAI_API_KEY

streamlit run app.py
```

---

## 💡 Example Queries

- "Who are the key researchers mentioned in this paper?"
- "What are the relationships between the proposed methods?"
- "What organizations are involved and what are their roles?"
- "Show me the knowledge graph of this document"

---

## 📚 References

- [GraphRAG: Unlocking LLM discovery on narrative private data (Microsoft, 2024)](https://arxiv.org/abs/2404.16130)
- [Knowledge Graph Enhanced RAG (2025)](https://arxiv.org/abs/2501.12948)
- [NetworkX Documentation](https://networkx.org/)

---

## 👨‍💻 Author

**Faizan Muktar Shaikh**
- 🔗 [LinkedIn](https://linkedin.com/in/faizansk25) | [GitHub](https://github.com/faizansk25)
