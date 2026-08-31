"""Entity Extractor — Extract named entities from text using spaCy."""

import re
from typing import List, Dict, Any


class EntityExtractor:
    """
    Extract named entities from text using spaCy NER.

    Entity types: PERSON, ORG, GPE, DATE, TECH, CONCEPT
    """

    # Technical terms often found in research papers
    TECH_TERMS = {
        "transformer", "attention", "bert", "gpt", "llm", "neural network",
        "deep learning", "machine learning", "nlp", "computer vision",
        "reinforcement learning", "gradient", "backpropagation",
        "convolutional", "recurrent", "lstm", "gru", "autoencoder",
        "diffusion", "gan", "vae", "transformer", "rag",
        "fine-tuning", "pre-training", "embeddings", "tokenization",
        "classification", "regression", "clustering", "detection",
        "segmentation", "generation", "inference", "training",
    }

    def extract(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract entities from text.

        Returns list of dicts with 'text', 'label', 'start', 'end'.
        """
        entities = []

        # Try spaCy first
        try:
            import spacy
            nlp = spacy.load("en_core_web_sm")
            doc = nlp(text)

            for ent in doc.ents:
                entities.append({
                    "text": ent.text.strip(),
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                })
        except (ImportError, OSError):
            # Fallback to regex-based extraction
            entities.extend(self._regex_extract(text))

        # Extract technical terms
        tech_entities = self._extract_tech_terms(text)
        entities.extend(tech_entities)

        # Deduplicate
        seen = set()
        unique = []
        for e in entities:
            key = (e["text"].lower(), e["label"])
            if key not in seen:
                seen.add(key)
                unique.append(e)

        return unique

    def _regex_extract(self, text: str) -> List[Dict[str, Any]]:
        """Fallback regex-based entity extraction."""
        entities = []

        # Organizations (capitalized multi-word)
        org_pattern = r"\b([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)+)\b"
        for match in re.finditer(org_pattern, text):
            entities.append({
                "text": match.group(),
                "label": "ORG",
                "start": match.start(),
                "end": match.end(),
            })

        # Dates
        date_pattern = r"\b(\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b"
        for match in re.finditer(date_pattern, text):
            entities.append({
                "text": match.group(),
                "label": "DATE",
                "start": match.start(),
                "end": match.end(),
            })

        return entities

    def _extract_tech_terms(self, text: str) -> List[Dict[str, Any]]:
        """Extract technical terms from text."""
        entities = []
        text_lower = text.lower()

        for term in self.TECH_TERMS:
            if term in text_lower:
                # Find actual position
                idx = text_lower.find(term)
                entities.append({
                    "text": text[idx:idx + len(term)],
                    "label": "TECH",
                    "start": idx,
                    "end": idx + len(term),
                })

        return entities

    def extract_relationships(self, entities: List[Dict], text: str) -> List[Dict[str, Any]]:
        """
        Extract simple relationships between entities.
        Uses proximity-based relationship detection.
        """
        relationships = []

        for i, e1 in enumerate(entities):
            for e2 in entities[i + 1:]:
                # Check if entities are close in text (within 100 chars)
                distance = abs(e1["start"] - e2["start"])
                if distance < 100 and e1["label"] != e2["label"]:
                    # Extract the text between them
                    start = min(e1["end"], e2["end"])
                    end = max(e1["start"], e2["start"])
                    between = text[start:end].strip()

                    if len(between) > 3:
                        relationships.append({
                            "source": e1["text"],
                            "target": e2["text"],
                            "relation": between[:50],
                            "source_type": e1["label"],
                            "target_type": e2["label"],
                        })

        return relationships[:50]  # Limit
