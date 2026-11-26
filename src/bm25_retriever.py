"""Lexical (BM25) retriever over the same chunk set as the vector index.

Pure vector search misses exact-term matches — asking for "ICH Q7" returns
semantically similar manufacturing text rather than the chunks that literally
name the guidance. BM25 is the other half of that trade: it is blind to
paraphrase but excellent on rare, exact tokens (document numbers, CFR cites,
section names). Hybrid retrieval combines the two.
"""

import json
import pathlib
import re

from rank_bm25 import BM25Okapi

from src.contracts import Chunk

CHUNKS_FILE = pathlib.Path("data/chunks.jsonl")

# Keep dotted section/regulation numbers intact ("211.100", "3.2.P.5") so a
# query for a specific CFR cite can match it exactly; everything else falls
# back to plain alphanumeric tokens ("ICH Q7" -> ["ich", "q7"]).
TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)+|[a-z]+\d+|[a-z]+|\d+")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def load_chunks(chunks_file: pathlib.Path = CHUNKS_FILE) -> list[Chunk]:
    chunks = []
    with open(chunks_file) as f:
        for line in f:
            record = json.loads(line)
            chunks.append(Chunk(
                id=record["id"],
                text=record["text"],
                source=record["source"],
                page=record["page"],
                section=record["section"],
                url=record["url"],
            ))
    return chunks


class BM25Retriever:
    """Implements the `Retriever` protocol using BM25 Okapi over chunk text."""

    def __init__(self, chunks: list[Chunk] | None = None,
                 chunks_file: pathlib.Path = CHUNKS_FILE):
        self.chunks = chunks if chunks is not None else load_chunks(chunks_file)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])
        self.last_scores: list[float] = []

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        self.last_scores = [float(scores[i]) for i in ranked]
        return [self.chunks[i] for i in ranked]


if __name__ == "__main__":
    retriever = BM25Retriever()
    print(f"Indexed {len(retriever.chunks)} chunks\n")

    for query in ["ICH Q7", "container closure system integrity testing"]:
        print(f"Query: {query}")
        for rank, chunk in enumerate(retriever.retrieve(query, k=3), 1):
            score = retriever.last_scores[rank - 1]
            print(f"  {rank}. [{score:.2f}] {chunk.source} p{chunk.page} — {chunk.text[:90]!r}")
        print()
