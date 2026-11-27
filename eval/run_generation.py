"""Part B of the evaluation: does the system write good, grounded answers?

Three stages, run in order:

    python -m eval.run_generation run      # the robot answers all 86 questions
    python -m eval.run_generation judge    # an LLM grader scores the answers (Ragas)
    python -m eval.run_generation summary  # print the score table

Useful options:
    --modes vector hybrid_rerank   only some retrieval modes
    --limit 3                      only the first N questions (smoke test)

Default modes are the three finalists from Part A: vector (baseline),
hybrid_rerank (best free option) and hybrid_rerank_cohere (most accurate).

Both `run` and `judge` save after every question and skip questions already
done, so an interrupted run (crash, rate limit, Ctrl-C) just resumes.

What gets measured
------------------
Deterministic (computed directly, no AI grader):
  answered        answerable questions the system actually answered
  wrong refusals  answerable questions it refused
  forced refusals refusals caused by the citation checker failing twice,
                  i.e. the model tried and could not produce valid citations
  correct refusal unanswerable questions it correctly refused
  citations valid every sentence carries an in-range [n] marker
  cited right page the answer cites at least one expected chunk

LLM-judged (Ragas, judge model pinned below, temperature 0):
  faithfulness      share of the answer's claims supported by the retrieved text
  answer relevancy  how directly the answer addresses the question
Judged only on answerable questions that were answered. Citation markers like
[1] are stripped before judging so they don't confuse the grader.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import pathlib
import re
import statistics
import time

from dotenv import load_dotenv

load_dotenv()

from src.citation_validator import CITATION_PATTERN  # noqa: E402
from src.config import get_retriever, resolve_mode  # noqa: E402
from src.pipeline import GENERATION_MODEL, PROMPT_VERSION, build_graph  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "eval" / "golden.jsonl"
OUTDIR = ROOT / "eval" / "results"
DEFAULT_MODES = ["vector", "hybrid_rerank", "hybrid_rerank_cohere"]

# The grader. Pinned so scores are comparable across runs. gpt-4o-mini keeps
# the whole judge pass well under a dollar; a stronger judge would be more
# reliable, which is worth stating in the write-up.
JUDGE_MODEL = "gpt-4o-mini"
JUDGE_EMBEDDINGS = "text-embedding-3-small"
JUDGE_CONCURRENCY = 6
# The judge lists a verdict per claim; on long answers the library's default
# output limit can cut that list off mid-way and crash the scoring call.
JUDGE_MAX_TOKENS = 4096

# Assumed gpt-4o-mini list prices (USD per 1M tokens), for a rough cost line
# only. Check current pricing before quoting these numbers anywhere.
PRICE_IN, PRICE_OUT = 0.15, 0.60


# ---------------------------------------------------------------- helpers --

def read_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def gen_path(mode: str) -> pathlib.Path:
    return OUTDIR / f"generation_{mode}.jsonl"


def judge_path(mode: str) -> pathlib.Path:
    return OUTDIR / f"judge_{mode}.jsonl"


def strip_markers(text: str) -> str:
    """Remove [1]-style citation markers before handing text to the grader."""
    return re.sub(r"\s*\[\d+\]", "", text).strip()


def clean(x):
    """Ragas can return NaN (e.g. no statements extracted); store that as None."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


# ------------------------------------------------------------ stage: run --

def run_mode(mode: str, golden: list[dict]) -> None:
    """Ask every golden question in one retrieval mode and save the answers."""
    mode = resolve_mode(mode)
    graph = build_graph()
    retriever = get_retriever(mode)
    path = gen_path(mode)
    done = {r["qid"] for r in read_jsonl(path)}
    todo = [q for q in golden if q["id"] not in done]
    print(f"\n=== {mode}: {len(todo)} to do, {len(done)} already saved ===")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        for i, q in enumerate(todo, 1):
            t0 = time.perf_counter()
            try:
                state = graph.invoke({"query": q["q"], "retrieval_mode": mode, "attempts": 0})
            except Exception as e:  # API hiccup: skip it, a rerun will retry
                print(f"  [{mode}] {q['id']} ERROR {e!r:.120} (will retry on next run)")
                continue
            wall_ms = (time.perf_counter() - t0) * 1000
            throttle_ms = getattr(retriever, "last_throttle_ms", 0.0) or 0.0

            contexts = state["contexts"]
            answer = state["answer_text"]
            abstained = state["abstained"]
            # The graph refuses two ways: the model says it lacks information
            # (valid=True), or the citation checker fails twice (valid=False).
            if not abstained:
                outcome = "answered"
            elif state.get("valid"):
                outcome = "refused"
            else:
                outcome = "forced_refusal"

            cited = sorted({int(n) for n in CITATION_PATTERN.findall(answer)})
            cited_ids = [contexts[n - 1].id for n in cited if 1 <= n <= len(contexts)]

            row = {
                "mode": mode, "qid": q["id"], "type": q["type"], "answerable": q["answerable"],
                "question": q["q"],
                "prompt_version": PROMPT_VERSION, "generation_model": GENERATION_MODEL,
                "answer": answer, "outcome": outcome, "attempts": state.get("attempts"),
                "citations_valid": bool(state.get("valid")) and outcome == "answered",
                "validation_errors": state.get("validation_errors", []),
                "cited": cited, "cited_ids": cited_ids,
                "contexts": [{"id": c.id, "text": c.text} for c in contexts],
                "retrieval_score": state.get("retrieval_score"),
                # wall clock minus Cohere trial-key waiting, which isn't real work
                "latency_ms": round(wall_ms - throttle_ms, 1),
                "usage": state.get("usage", {}),
            }
            if q["answerable"]:
                row["cited_expected"] = bool(set(cited_ids) & set(q["expected_chunk_ids"]))
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"  [{mode}] {i:>2}/{len(todo)} {q['id']:<5} {outcome}")


# ---------------------------------------------------------- stage: judge --

async def judge_mode(mode: str) -> None:
    """Score saved answers with Ragas faithfulness and answer relevancy."""
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms.base import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    client = AsyncOpenAI()
    llm = llm_factory(JUDGE_MODEL, client=client, temperature=0, max_tokens=JUDGE_MAX_TOKENS)
    embeddings = embedding_factory("openai", model=JUDGE_EMBEDDINGS, client=client)
    faithfulness = Faithfulness(llm=llm)
    relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)

    rows = [r for r in read_jsonl(gen_path(mode)) if r["answerable"] and r["outcome"] == "answered"]
    done = {r["qid"] for r in read_jsonl(judge_path(mode))}
    todo = [r for r in rows if r["qid"] not in done]
    print(f"\n=== judging {mode}: {len(todo)} to do, {len(done)} already scored ===")
    if not todo:
        return

    gate = asyncio.Semaphore(JUDGE_CONCURRENCY)

    async def score_one(r: dict) -> dict:
        async with gate:
            question, answer = r["question"], strip_markers(r["answer"])
            contexts = [c["text"] for c in r["contexts"]]
            f = await faithfulness.ascore(user_input=question, response=answer, retrieved_contexts=contexts)
            a = await relevancy.ascore(user_input=question, response=answer)
            return {"mode": mode, "qid": r["qid"], "judge_model": JUDGE_MODEL,
                    "faithfulness": clean(f.value), "answer_relevancy": clean(a.value)}

    async def safe(r: dict):
        try:
            return await score_one(r)
        except Exception as e:  # don't save failures, so a rerun retries them
            print(f"  [judge {mode}] {r['qid']} ERROR {e!r:.150}")
            return None

    with judge_path(mode).open("a") as out:
        for i, coro in enumerate(asyncio.as_completed([safe(r) for r in todo]), 1):
            result = await coro
            if result:
                out.write(json.dumps(result) + "\n")
                out.flush()
                print(f"  [judge {mode}] {i:>2}/{len(todo)} {result['qid']:<5} "
                      f"faith={result['faithfulness']} rel={result['answer_relevancy']}")


# -------------------------------------------------------- stage: summary --

def pct(num: int, den: int) -> str:
    return f"{100 * num / den:.0f}% ({num}/{den})" if den else "-"


def avg(xs: list) -> str:
    xs = [x for x in xs if x is not None]
    return f"{statistics.mean(xs):.2f} (n={len(xs)})" if xs else "-"


def summarize(modes: list[str]) -> str:
    lines = [
        "| Mode | Answered | Wrong refusals | Forced refusals | Correct refusals | "
        "Citations valid | Cited right page | Faithfulness | Answer relevancy | Median s | p95 s | ~Cost |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ambiguous_notes = []
    for mode in modes:
        rows = read_jsonl(gen_path(mode))
        if not rows:
            continue
        judged = {r["qid"]: r for r in read_jsonl(judge_path(mode))}

        ans = [r for r in rows if r["answerable"]]
        unans = [r for r in rows if r["type"] == "unanswerable"]
        amb = [r for r in rows if r["type"] == "ambiguous"]
        answered = [r for r in ans if r["outcome"] == "answered"]

        lat = sorted(r["latency_ms"] for r in rows)
        p95 = lat[max(0, int(len(lat) * 0.95) - 1)]
        tok_in = sum(r["usage"].get("prompt_tokens", 0) for r in rows)
        tok_out = sum(r["usage"].get("completion_tokens", 0) for r in rows)
        cost = tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT

        lines.append(
            f"| {mode} "
            f"| {pct(len(answered), len(ans))} "
            f"| {pct(sum(r['outcome'] != 'answered' for r in ans), len(ans))} "
            f"| {sum(r['outcome'] == 'forced_refusal' for r in rows)} "
            f"| {pct(sum(r['outcome'] != 'answered' for r in unans), len(unans))} "
            f"| {pct(sum(r['citations_valid'] for r in answered), len(answered))} "
            f"| {pct(sum(r.get('cited_expected', False) for r in answered), len(answered))} "
            f"| {avg([judged[r['qid']]['faithfulness'] for r in answered if r['qid'] in judged])} "
            f"| {avg([judged[r['qid']]['answer_relevancy'] for r in answered if r['qid'] in judged])} "
            f"| {statistics.median(lat) / 1000:.1f} | {p95 / 1000:.1f} | ${cost:.2f} |"
        )
        if amb:
            ambiguous_notes.append(
                f"- `{mode}`: refused {sum(r['outcome'] != 'answered' for r in amb)} of {len(amb)} vague questions")

    out = "\n".join(lines)
    out += ("\n\nRefusals are not yet driven by the retrieval score - the model decides "
            "on its own. Calibrating a score threshold is the next step.")
    out += f"\nJudge: {JUDGE_MODEL}, temperature 0. Cost is a rough estimate from assumed list prices."
    if ambiguous_notes:
        out += "\n\nVague questions (no right answer; shown for interest):\n" + "\n".join(ambiguous_notes)
    return out


# ------------------------------------------------------------------ main --

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["run", "judge", "summary"])
    p.add_argument("--modes", nargs="+", default=DEFAULT_MODES)
    p.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    a = p.parse_args()

    if a.stage == "run":
        golden = read_jsonl(GOLDEN)[: a.limit] if a.limit else read_jsonl(GOLDEN)
        for mode in a.modes:
            run_mode(mode, golden)
    elif a.stage == "judge":
        for mode in a.modes:
            asyncio.run(judge_mode(mode))

    table = summarize(a.modes)
    print("\n" + table)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "generation_summary.md").write_text(table + "\n")
    print(f"\nSaved -> {OUTDIR / 'generation_summary.md'}")


if __name__ == "__main__":
    main()
