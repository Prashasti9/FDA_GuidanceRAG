"""Build the golden evaluation set.

Two stages, with a human in between:

    python -m eval.build_golden draft    --n 60     # -> eval/golden_draft.csv
    # ...you review and edit that CSV by hand...
    python -m eval.build_golden compile             # -> eval/golden.jsonl

Stage 1 samples real chunks (filtering cover pages, TOCs and boilerplate),
has an LLM draft one question per chunk, and writes a CSV for review.
Stage 2 merges your reviewed CSV with the hand-written questions in
eval/golden_manual.jsonl and validates every expected_chunk_id against
data/chunks.jsonl, so a typo'd id fails loudly here instead of silently
scoring as a retrieval miss forever.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import re
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "chunks.jsonl"
DRAFT_CSV = ROOT / "eval" / "golden_draft.csv"        # written by `draft`
REVIEWED_CSV = ROOT / "eval" / "golden_reviewed.csv"  # read by `compile` (human/AI-reviewed copy)
MANUAL = ROOT / "eval" / "golden_manual.jsonl"
OUT = ROOT / "eval" / "golden.jsonl"

DRAFT_MODEL = "gpt-4o-mini"

BOILERPLATE = (
    "additional copies are available",
    "silver spring, md",
    "druginfo@fda.hhs.gov",
    "u.s. department of health and human services",
    "table of contents",
    "this guidance represents the current thinking",
    "office of communications, division of drug information",
)


def load_chunks() -> list[dict]:
    with CHUNKS.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def is_junk(c: dict) -> bool:
    """True for cover pages, TOCs, contact blocks and line-number soup."""
    text = c["text"]
    dense = re.sub(r"\s+", " ", text).strip()

    if c.get("page", 0) <= 3:                 # front matter
        return True
    if len(dense) < 400:                      # too thin to ask about
        return True
    if len(dense) / max(len(text), 1) < 0.55:  # whitespace-heavy layout page
        return True
    if re.search(r"\.{5,}", text):            # dot leaders => table of contents
        return True

    low = dense.lower()
    if any(b in low for b in BOILERPLATE) and len(dense) < 900:
        return True

    alpha = sum(ch.isalpha() for ch in dense)
    if alpha / max(len(dense), 1) < 0.60:     # mostly line numbers / digits
        return True
    return False


def sample(chunks: list[dict], n: int, per_source: int = 2, seed: int = 7) -> list[dict]:
    """Stratified sample so one long guidance can't dominate the set."""
    rng = random.Random(seed)
    usable = [c for c in chunks if not is_junk(c)]
    by_source: dict[str, list[dict]] = defaultdict(list)
    for c in usable:
        by_source[c["source"]].append(c)

    picked: list[dict] = []
    sources = sorted(by_source)
    rng.shuffle(sources)
    for src in sources:
        pool = by_source[src]
        rng.shuffle(pool)
        picked.extend(pool[:per_source])
    rng.shuffle(picked)

    print(f"{len(chunks)} chunks -> {len(usable)} usable "
          f"({len(chunks) - len(usable)} filtered) across {len(by_source)} documents")
    return picked[:n]


DRAFT_PROMPT = """You are helping build an evaluation set for a RAG system over FDA \
CMC guidance documents.

Below is one chunk from one guidance. Write ONE question that:
- is answerable ONLY from this chunk, not from general pharma knowledge
- a regulatory affairs professional would plausibly ask
- does not quote the chunk verbatim or say "according to this document"
- avoids line numbers and page furniture

Then write the answer, grounded strictly in the chunk, in 1-3 sentences.

Finally classify the question as exactly one of:
  single   - plain factual lookup
  keyword  - hinges on an exact term, CFR cite, or section number (e.g. 21 CFR 211.100)

Return strict JSON: {{"question": "...", "answer": "...", "type": "single"}}

CHUNK (from {source}, page {page}, section "{section}"):
---
{text}
---"""


def draft(n: int) -> None:
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    client = OpenAI()
    picked = sample(load_chunks(), n)

    rows = []
    for i, c in enumerate(picked, 1):
        msg = DRAFT_PROMPT.format(
            source=c["source"], page=c["page"],
            section=c.get("section", ""), text=c["text"][:4000],
        )
        resp = client.chat.completions.create(
            model=DRAFT_MODEL,
            messages=[{"role": "user", "content": msg}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        try:
            d = json.loads(resp.choices[0].message.content)
        except json.JSONDecodeError:
            print(f"  [{i}] unparseable response, skipped")
            continue

        rows.append({
            "qid": f"q{i:03d}",
            "question": d.get("question", ""),
            "expected_answer": d.get("answer", ""),
            "type": d.get("type", "single"),
            "expected_chunk_id": c["id"],
            "source": c["source"],
            "page": c["page"],
            "section": c.get("section", ""),
            "keep": "Y",
            "notes": "",
            "chunk_text": re.sub(r"\s+", " ", c["text"])[:1500],
        })
        print(f"  [{i}/{len(picked)}] {c['id']}")

    DRAFT_CSV.parent.mkdir(exist_ok=True)
    with DRAFT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} drafts -> {DRAFT_CSV}")
    print("Review it: fix questions, correct answers, set keep=N to drop one.")


def compile_set() -> None:
    chunk_ids = {c["id"] for c in load_chunks()}
    records: list[dict] = []

    if REVIEWED_CSV.exists():
        with REVIEWED_CSV.open() as f:
            for row in csv.DictReader(f):
                if row["keep"].strip().upper() != "Y":
                    continue
                records.append({
                    "id": row["qid"],
                    "q": row["question"].strip(),
                    "expected_answer": row["expected_answer"].strip(),
                    "expected_chunk_ids": [row["expected_chunk_id"].strip()],
                    "answerable": True,
                    "type": row["type"].strip() or "single",
                })

    if MANUAL.exists():
        with MANUAL.open() as f:
            for line in f:
                if line.strip() and not line.lstrip().startswith("//"):
                    records.append(json.loads(line))

    # The check Rachel asked for: every expected id must really exist.
    bad = [(r["id"], cid) for r in records
           for cid in r.get("expected_chunk_ids", []) if cid not in chunk_ids]
    if bad:
        print("FAIL - these expected_chunk_ids are not in data/chunks.jsonl:")
        for qid, cid in bad:
            print(f"  {qid}: {cid}")
        raise SystemExit(1)

    seen = set()
    for r in records:
        if r["id"] in seen:
            raise SystemExit(f"FAIL - duplicate question id: {r['id']}")
        seen.add(r["id"])

    with OUT.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    counts: dict[str, int] = defaultdict(int)
    for r in records:
        counts[r["type"]] += 1
    unanswerable = sum(1 for r in records if not r["answerable"])

    print(f"Wrote {len(records)} questions -> {OUT}")
    print(f"  unanswerable: {unanswerable} ({unanswerable / max(len(records),1):.0%})")
    for t, n in sorted(counts.items()):
        print(f"  {t:12s} {n}")
    if unanswerable < 10:
        print("\nWARNING: fewer than 10 unanswerable questions. Abstention metrics "
              "will be too noisy to calibrate a threshold on.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["draft", "compile"])
    p.add_argument("--n", type=int, default=60)
    a = p.parse_args()
    draft(a.n) if a.stage == "draft" else compile_set()
