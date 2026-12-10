"""Load Markdown sources and split them into citable chunks.

Chunking strategy
-----------------
Every knowledge-base article is a ``# Title`` followed by short paragraphs
(each under ~50 words), and each paragraph states one rule (who qualifies,
the deadline, the exception, ...). So:

* **Paragraph = chunk.** Blank lines are the boundaries; a chunk never mixes
  two rules, so a retrieved chunk is evidence for one specific claim.
* **Window fallback.** A paragraph longer than ``max_words`` is split into
  overlapping word windows (default 120 words, 20 overlap) so that no chunk
  exceeds the embedding model's useful input length (MiniLM truncates at 256
  word pieces). No current paragraph triggers this; it is a guard for
  future, longer articles.
* **Title in the embedded text.** A paragraph such as "Finance reviews a
  complete request within three business days" does not say *which*
  request. ``embedding_text`` prefixes the article title so that the vector
  carries the topic, while ``text`` stays the clean paragraph that is shown
  and cited.
"""

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    document_id: str  # filename stem, used for citations: [billing-refunds]
    title: str
    body: str
    source_path: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<document_id>#<position>"
    document_id: str
    title: str
    position: int  # 0-based order of the chunk within its document
    text: str
    word_count: int
    source_path: str

    @property
    def embedding_text(self) -> str:
        return f"{self.title}\n{self.text}"

    def to_payload(self) -> dict:
        return asdict(self)


def load_documents(directory: Path) -> list[Document]:
    """Read every ``*.md`` file, unchanged, in a stable (sorted) order."""

    documents = []
    for path in sorted(directory.glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"{path.name}: first line must be a '# Title' heading")
        title = lines[0][2:].strip()
        body = "\n".join(lines[1:]).strip()
        if not body:
            raise ValueError(f"{path.name}: document has no body text")
        documents.append(Document(path.stem, title, body, str(path.name)))
    if not documents:
        raise ValueError(f"No Markdown documents found in {directory}")
    return documents


def _split_paragraphs(body: str) -> list[str]:
    # Re-flow hard-wrapped lines so each paragraph becomes one line of text.
    return [" ".join(p.split()) for p in body.split("\n\n") if p.strip()]


def _windows(words: list[str], max_words: int, overlap: int) -> list[list[str]]:
    if len(words) <= max_words:
        return [words]
    step = max_words - overlap
    windows = []
    for start in range(0, len(words), step):
        windows.append(words[start : start + max_words])
        if start + max_words >= len(words):
            break
    return windows


def chunk_document(
    document: Document, max_words: int = 120, overlap_words: int = 20
) -> list[Chunk]:
    if max_words < 1 or not 0 <= overlap_words < max_words:
        raise ValueError("Need max_words >= 1 and 0 <= overlap_words < max_words")
    chunks = []
    for paragraph in _split_paragraphs(document.body):
        for window in _windows(paragraph.split(), max_words, overlap_words):
            position = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}#{position}",
                    document_id=document.document_id,
                    title=document.title,
                    position=position,
                    text=" ".join(window),
                    word_count=len(window),
                    source_path=document.source_path,
                )
            )
    return chunks


def chunk_documents(
    documents: list[Document], max_words: int = 120, overlap_words: int = 20
) -> list[Chunk]:
    return [
        chunk
        for document in documents
        for chunk in chunk_document(document, max_words, overlap_words)
    ]
