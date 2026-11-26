"""Part A of the evaluation: can each retrieval mode find the right page?

Retrieval only — no answer generation — so it costs almost nothing.
For every question in eval/golden.jsonl and every retrieval mode it records
the top-5 chunk ids, then scores them against expected_chunk_ids.

    python -m eval.run_retrieval                       # all four modes
    python -m eval.run_retrieval --modes vector hybrid # just some
    python -m eval.run_retrieval --summary-only        # re-print the table

Each mode writes eval/results/retrieval_<mode>.jsonl, and the summary is
built from whatever mode files exist. So the slow Cohere mode (trial key:
10 calls/min, ~10 minutes for the full set) can be run on its own.

Metrics, over answerable questions only:
  recall@5  - at least one expected chunk is in the top 5
  MRR@5     - 1 / rank of the first expected chunk (0 if none in top 5)
  multi_all - for two-page questions: EVERY required page found. Needs an
              `expected_parts` field (list of id-groups) on those questions;
              shown as n/a until it exists.
Unanswerable and ambiguous questions are still run, because the rerank
modes' top_score on them is what Day 2 calibrates abstention on.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time

from dotenv import load_dotenv

load_dotenv()

from src.config import RETRIEVAL_MODES, get_retriever  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "eval" / "golden.jsonl"
OUTDIR = ROOT / "eval" / "results"
K = 5


def load_golden() -> list[dict]:
    with GOLDEN.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def score(q: dict, retrieved: list[str]) -> dict:
    expected = set(q["expected_chunk_ids"])
    rank = next((i + 1 for i, cid in enumerate(retrieved) if cid in expected), None)
    out = {"hit": rank is not None, "rr": (1.0 / rank) if rank else 0.0, "rank": rank}
    parts = q.get("expected_parts")
    if parts:
        got = set(retrieved)
        out["all_found"] = all(set(p) & got for p in parts)
    return out


def run_mode(mode: str, golden: list[dict]) -> None:
    retriever = get_retriever(mode)
    retriever.retrieve("stability testing requirements", k=K)  # warm-up: keep model load out of timings

    rows = []
    for i, q in enumerate(golden, 1):
        t0 = time.perf_counter()
        chunks = retriever.retrieve(q["q"], k=K)
        wall = (time.perf_counter() - t0) * 1000
        split = getattr(retriever, "last_latency_ms", None)
        ids = [c.id for c in chunks]

        row = {
            "mode": mode, "qid": q["id"], "type": q["type"], "answerable": q["answerable"],
            "retrieved": ids,
            # rerank modes report their own split, which excludes rate-limit waits
            "latency_ms": round(sum(split.values()) if split else wall, 1),
            "top_score": getattr(retriever, "top_score", None),
        }
        if q["answerable"]:
            row.update(score(q, ids))
        rows.append(row)
        mark = "" if not q["answerable"] else ("hit " if row["hit"] else "MISS")
        print(f"  [{mode}] {i:>2}/{len(golden)} {q['id']} {mark}", flush=True)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    with (OUTDIR / f"retrieval_{mode}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def pct(xs) -> str:
    xs = list(xs)
    return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"


def summarize() -> str:
    lines = [
        "| Mode | Recall@5 | MRR@5 | Single | Keyword | Multi (any) | Multi (all) | Median ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    scores_note = []
    n_ans = None
    for mode in RETRIEVAL_MODES:
        path = OUTDIR / f"retrieval_{mode}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.open()]
        ans = [r for r in rows if r["answerable"]]
        n_ans = len(ans)
        by = lambda t: [r["hit"] for r in ans if r["type"] == t]
        multi = [r for r in ans if r["type"] == "multi"]
        all_vals = [r["all_found"] for r in multi if "all_found" in r]
        lat = sorted(r["latency_ms"] for r in rows)
        p95 = lat[max(0, int(len(lat) * 0.95) - 1)]
        lines.append(
            f"| {mode} | {pct(r['hit'] for r in ans)} | {statistics.mean(r['rr'] for r in ans):.2f} "
            f"| {pct(by('single'))} | {pct(by('keyword'))} | {pct(by('multi'))} "
            f"| {pct(all_vals) if all_vals else 'n/a'} | {statistics.median(lat):.0f} | {p95:.0f} |"
        )
        a = [r["top_score"] for r in rows if r["answerable"] and r["top_score"] is not None]
        u = [r["top_score"] for r in rows if r["type"] == "unanswerable" and r["top_score"] is not None]
        if a and u:
            scores_note.append(f"- `{mode}` top_score median: answerable **{statistics.median(a):+.3f}** "
                               f"vs unanswerable **{statistics.median(u):+.3f}**")

    out = "\n".join(lines)
    if n_ans:
        out += (f"\n\n{n_ans} answerable questions. At this sample size each recall figure "
                f"carries roughly +/-10 points of uncertainty, so treat small gaps as ties.")
    if scores_note:
        out += "\n\nAbstention signal preview (higher gap = easier to set a refusal threshold):\n" + "\n".join(scores_note)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", choices=list(RETRIEVAL_MODES))
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()

    if not a.summary_only:
        golden = load_golden()
        for mode in a.modes or list(RETRIEVAL_MODES):
            print(f"\n=== {mode} ===")
            run_mode(mode, golden)

    table = summarize()
    print("\n" + table)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "retrieval_summary.md").write_text(table + "\n")
    print(f"\nSaved -> {OUTDIR / 'retrieval_summary.md'}")


if __name__ == "__main__":
    main()
