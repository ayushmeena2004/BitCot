"""Vector store for the destination guides (in-memory ChromaDB)."""

import re
import unicodedata
import uuid

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from tripmate.knowledge.chunking import Chunk


class DestinationStore:
    def __init__(
        self,
        chunks: list[Chunk],
        top_k: int = 3,
        min_similarity: float = 0.25,
        embedding_function: EmbeddingFunction[Documents] | None = None,
    ) -> None:
        self.cities = sorted({chunk.city for chunk in chunks})
        self._top_k = top_k
        self._min_similarity = min_similarity
        client = chromadb.EphemeralClient(ChromaSettings(anonymized_telemetry=False))
        # Ephemeral clients share memory within a process, hence the unique name.
        self._collection = client.create_collection(
            name=f"destinations-{uuid.uuid4().hex}",
            # Chroma's default is all-MiniLM-L6-v2, run locally through ONNX.
            embedding_function=embedding_function or DefaultEmbeddingFunction(),
            configuration={"hnsw": {"space": "cosine"}},
        )
        self._collection.add(
            ids=[str(i) for i in range(len(chunks))],
            documents=[chunk.text for chunk in chunks],
            metadatas=[{"city": chunk.city, "topic": chunk.topic} for chunk in chunks],
        )

    def cities_in(self, query: str) -> list[str]:
        """Covered cities named in the query, ignoring case and accents."""
        folded = _fold(query)
        return [c for c in self.cities if re.search(rf"\b{re.escape(_fold(c))}\b", folded)]

    def search(self, query: str) -> list[str]:
        """Return the most relevant chunks, best first within each city.

        Only covered cities named in the query are searched, each separately. A
        query about any other place returns nothing, so one city's rules can never
        be passed off as another's.
        """
        return [
            text
            for city in self.cities_in(query)
            for text in self._search_one(query, {"city": city})
        ]

    def _search_one(self, query: str, where: dict[str, str]) -> list[str]:
        found = self._collection.query(
            query_texts=[query],
            n_results=self._top_k,
            where=where,
            include=["documents", "distances"],
        )
        return [
            text
            for text, distance in zip(found["documents"][0], found["distances"][0])
            if 1 - distance >= self._min_similarity
        ]


def _fold(text: str) -> str:
    """Lower case without accents, so 'Reykjavík' matches 'Reykjavik'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()
