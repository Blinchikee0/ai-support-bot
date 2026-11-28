"""Loads the business knowledge base and finds the parts relevant to a question.

Uses BM25 scoring over small chunks of the markdown files. It's simple, fast and
needs no extra services, which is enough for a typical FAQ of a small business.
For bigger knowledge bases it can be swapped for embeddings and a vector store.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set(
    "a an the and or but if of to in on at for with by from is are was were be been do does did "
    "i you we they he she it my your our their me us them this that these those what which who "
    "how can could would should will just about as not no yes so than then there here have has had".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


@dataclass
class Chunk:
    source: str
    title: str
    text: str


def split_markdown(source: str, content: str) -> list[Chunk]:
    """One chunk per '## ' section, so every answer has a clear heading."""
    chunks, title, buf = [], source, []
    for line in content.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                chunks.append(Chunk(source, title, "\n".join(buf).strip()))
            title, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line)
    if "".join(buf).strip():
        chunks.append(Chunk(source, title, "\n".join(buf).strip()))
    return chunks


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.title + " " + c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(term for d in self.docs for term in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_folder(cls, folder: str | Path) -> "KnowledgeBase":
        chunks = []
        for path in sorted(Path(folder).glob("*.md")):
            chunks += split_markdown(path.stem, path.read_text(encoding="utf-8"))
        return cls(chunks)

    def search(self, question: str, top_k: int = 3) -> list[tuple[float, Chunk]]:
        terms = tokenize(question)
        scored = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for t in terms:
                if t not in doc:
                    continue
                tf = doc[t]
                norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len))
                score += self.idf[t] * norm
            if score > 0:
                scored.append((score, self.chunks[i]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]
