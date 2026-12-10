"""Top-k vector search and the lexical applicability signal.

Two signals decide whether retrieved evidence is good enough to answer:

* **Similarity** of the best hit (cosine, from Qdrant).
* **Term coverage**: the share of the question's key terms that appear in
  the evidence of a single document. Similarity measures "same topic";
  coverage catches questions whose *specific* subject (students, annual
  subscriptions, ...) is absent from the evidence even though the topic is
  close. Terms are lower-cased, stop words removed, and cut to a 5-letter
  prefix so that simple variants match (authenticator/authentication,
  limiting/limit, replace/replaced).
"""

import re
from dataclasses import dataclass

from qdrant_client import QdrantClient

from .config import COLLECTION_NAME
from .index import Embedder
from .ingestion import Chunk

STOPWORDS = frozenset(
    """a about after all am an and any are as at be been before but by can could
    did do does for from had has have how i if in into is it its me more most my
    no not of on or other our should so some such than that the their them then
    there these they this to too was we were what when where which who why will
    with would you your""".split()
)
STEM_LENGTH = 5


def key_terms(text: str) -> set[str]:
    return {
        word[:STEM_LENGTH]
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOPWORDS
    }


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

    @property
    def document_id(self) -> str:
        return self.chunk.document_id


def term_coverage(question: str, hits: list[Hit]) -> float:
    """Best per-document share of question terms found in title + text."""

    wanted = key_terms(question)
    if not wanted or not hits:
        return 0.0
    best = 0.0
    for doc_id in dict.fromkeys(h.document_id for h in hits):
        evidence = set().union(
            *(
                key_terms(f"{h.chunk.title} {h.chunk.text}")
                for h in hits
                if h.document_id == doc_id
            )
        )
        best = max(best, len(wanted & evidence) / len(wanted))
    return best


class Retriever:
    def __init__(self, client: QdrantClient, embedder: Embedder) -> None:
        self.client = client
        self.embedder = embedder

    def search(self, question: str, limit: int) -> list[Hit]:
        vector = self.embedder.encode([question])[0]
        response = self.client.query_points(
            COLLECTION_NAME, query=vector.tolist(), limit=limit, with_payload=True
        )
        return [
            Hit(Chunk(**point.payload), float(point.score)) for point in response.points
        ]
