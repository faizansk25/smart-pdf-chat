"""Knowledge Graph Builder — Build and query knowledge graphs from entities."""

from typing import List, Dict, Any, Optional
import networkx as nx


class KnowledgeGraphBuilder:
    """
    Build and maintain a knowledge graph from extracted entities.

    Uses NetworkX for graph operations and community detection.
    """

    def __init__(self):
        self.graph = nx.Graph()
        self.communities = []

    def build_from_entities(self, entities: List[Dict[str, Any]], relationships: List[Dict] = None):
        """
        Build graph from extracted entities and relationships.

        Args:
            entities: List of entity dicts with 'text' and 'label'
            relationships: Optional list of relationship dicts
        """
        # Add entity nodes
        for entity in entities:
            text = entity["text"]
            label = entity.get("label", "UNKNOWN")

            if text in self.graph:
                self.graph.nodes[text]["count"] += 1
            else:
                self.graph.add_node(text, label=label, count=1)

        # Add relationships as edges
        if relationships:
            for rel in relationships:
                src = rel["source"]
                tgt = rel["target"]
                relation = rel.get("relation", "related_to")

                if self.graph.has_edge(src, tgt):
                    self.graph[src][tgt]["weight"] += 1
                    self.graph[src][tgt]["relations"].append(relation)
                else:
                    self.graph.add_edge(src, tgt, weight=1, relations=[relation])

        # Auto-detect communities
        self._detect_communities()

    def _detect_communities(self):
        """Detect communities using greedy modularity."""
        if len(self.graph.nodes) < 2:
            return

        try:
            from networkx.algorithms.community import greedy_modularity_communities
            communities = greedy_modularity_communities(self.graph)
            self.communities = [list(c) for c in communities]
        except Exception:
            self.communities = []

    def get_entity_context(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Find relevant entities and their neighbors for a query.

        Returns context enriched with graph relationships.
        """
        query_lower = query.lower()
        relevant = []

        # Score nodes by relevance to query
        for node in self.graph.nodes:
            if any(word in node.lower() for word in query_lower.split()):
                # Get neighbors
                neighbors = list(self.graph.neighbors(node))
                neighbor_info = []
                for n in neighbors[:5]:
                    edge_data = self.graph[node][n]
                    neighbor_info.append({
                        "name": n,
                        "relation": edge_data.get("relations", ["related"])[0],
                    })

                relevant.append({
                    "entity": node,
                    "label": self.graph.nodes[node].get("label", "UNKNOWN"),
                    "connections": neighbor_info,
                    "degree": self.graph.degree(node),
                })

        # Sort by connections (most connected first)
        relevant.sort(key=lambda x: x["degree"], reverse=True)
        return relevant[:top_k]

    def get_communities(self) -> List[List[str]]:
        """Get detected communities."""
        return self.communities

    def get_stats(self) -> Dict[str, int]:
        """Get graph statistics."""
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "communities": len(self.communities),
            "density": round(nx.density(self.graph), 4) if self.graph.number_of_nodes() > 1 else 0,
        }

    def get_subgraph(self, center_entity: str, depth: int = 2) -> nx.Graph:
        """Get a subgraph around a specific entity."""
        if center_entity not in self.graph:
            return nx.Graph()

        nodes = {center_entity}
        current = {center_entity}

        for _ in range(depth):
            next_level = set()
            for node in current:
                next_level.update(self.graph.neighbors(node))
            nodes.update(next_level)
            current = next_level

        return self.graph.subgraph(nodes).copy()
