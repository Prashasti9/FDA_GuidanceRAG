"""Quality gate: a short, fixed exam that CI runs on every pull request.

If any check falls below its threshold, this script exits with code 1. GitHub
then marks the pull request's check red, and the branch ruleset can block the
merge. That is what stops a change from quietly making the system worse.

    python -m eval.gate                   # the full gate (what CI runs)
    python -m eval.gate --retrieval-only  # retrieval checks only: ~1 cent, ~1 minute

The checks
----------
Retrieval, on all 66 answerable golden questions (mode: GATE_MODE):
  recall_at_5       the right page is somewhere in the top 5
  mrr_at_5          how high the right page is ranked

Generation, on all 12 unanswerable questions plus a fixed sample of
answerable ones (same sample every run, so runs are comparable):
  correct_refusals  share of unanswerable questions the system refused
  answered          share of sampled answerable questions it answered
  citations_valid   share of answers whose citations pass the validator
  faithfulness      mean Ragas faithfulness of those answers (LLM judge)

Thresholds sit a little below the scores measured when the gate was set up
(recall 92%, MRR 0.73, refusals 12/12, answered 100%, citations 100%,
faithfulness 0.98), so normal run-to-run wobble passes and only a real
regression fails. Raise them as the system improves.

Faithfulness gets a wider margin. The LLM judge is not fully repeatable: the
same code scored 0.97, 0.98 and 0.89 on different runs, and with 20 answers one
harshly graded answer moves the mean by about 0.05. At 0.90 the gate failed
unchanged code; 0.85 sits below that wobble but above the deliberately broken
reranker (0.83). The report names any answer scoring below LOW_FAITHFULNESS,
so a failure shows which answer to inspect.

If the LLM judge cannot score an answer, that answer is skipped and listed in
the report. If more than MAX_JUDGE_ERROR_SHARE of answers can't be judged, the
faithfulness check fails: we can't vouch for what we couldn't measure. And if
the generation checks crash outright, they count as failed but the report still
prints, so a crash can never hide the retrieval results.

Cohere is deliberately not used here: its trial key allows 10 calls a minute,
which would make every pull request slow and flaky.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import random
import statistics
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from eval import run_generation as rg  # noqa: E402  (judge settings + helpers)
from eval import run_retrieval as rr   # noqa: E402  (retrieval scoring)
from src.citation_validator import validate_citations  # noqa: E402
from src.config import get_retriever  # noqa: E402

GATE_MODE = "hybrid_rerank"

THRESHOLDS = {
    "recall_at_5": 0.85,
    "mrr_at_5": 0.65,
    "correct_refusals": 1.00,
    "answered": 0.90,
    "citations_valid": 0.95,
    "faithfulness": 0.85,   # wider margin: the LLM judge is noisy (see docstring)
}

MAX_JUDGE_ERROR_SHARE = 0.2   # above this, faithfulness can't be trusted -> fail
LOW_FAITHFULNESS = 0.7        # answers scoring below this are named in the report

SAMPLE_SIZE = 20   # answerable questions used for the (paid) generation checks
SAMPLE_SEED = 42   # fixed, so every run tests the same questions

REPORT = rr.OUTDIR / "gate_report.md"


# ------------------------------------------------------------------ timing --
# The exam takes several minutes in CI and used to print nothing until the end.
# These lines show, live in the job log, how long each part took and how that
# time splits between searching, reranking and writing answers.

TIMINGS: list[str] = []


def log_time(part: str, start: float, totals: dict | None = None) -> None:
    line = f"{part}: {time.perf_counter() - start:.0f} s"
    if totals:
        line += " (" + ", ".join(f"{k} {v / 1000:.0f} s" for k, v in totals.items()) + ")"
    TIMINGS.append(line)
    print(f"[gate] {line}", flush=True)


def add_latency(totals: dict, latency: dict | None) -> None:
    """Sum the per-stage milliseconds (retrieve / rerank / generate) a call reports."""
    for k, v in (latency or {}).items():
        totals[k] = totals.get(k, 0.0) + v


def remember_rerank_results(retriever) -> None:
    """Within one gate run, search and rerank each question only once.

    The 20 sampled questions are also part of the 66-question search test, so
    without this their 50 candidates go through the cross-encoder twice, and
    on the CI machine reranking is about 80% of the exam's time. The pipeline
    asks get_retriever() for the same cached instance, so it sees this too.
    A repeat returns the remembered chunks and score, with zero search time.
    """
    original = retriever.retrieve
    memo: dict[tuple[str, int], tuple] = {}

    def retrieve(query: str, k: int = 5):
        key = (query, k)
        if key in memo:
            chunks, top_score = memo[key]
            retriever.top_score = top_score
            retriever.last_latency_ms = {"retrieve": 0.0, "rerank": 0.0}
            return chunks
        chunks = original(query, k=k)
        memo[key] = (chunks, getattr(retriever, "top_score", None))
        return chunks

    retriever.retrieve = retrieve


def load_golden() -> list[dict]:
    with rr.GOLDEN.open() as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------- retrieval --

def check_retrieval(golden: list[dict]) -> tuple[dict, list[str]]:
    retriever = get_retriever(GATE_MODE)
    answerable = [q for q in golden if q["answerable"]]
    hits, rrs, misses = [], [], []
    start, totals = time.perf_counter(), {}
    for q in answerable:
        ids = [c.id for c in retriever.retrieve(q["q"], k=rr.K)]
        add_latency(totals, getattr(retriever, "last_latency_ms", None))
        s = rr.score(q, ids)
        hits.append(s["hit"])
        rrs.append(s["rr"])
        if not s["hit"]:
            misses.append(q["id"])
    log_time(f"search test ({len(answerable)} questions)", start, totals)
    scores = {"recall_at_5": sum(hits) / len(hits), "mrr_at_5": statistics.mean(rrs)}
    notes = [f"retrieval misses: {', '.join(misses) or 'none'}"]
    return scores, notes


# -------------------------------------------------------------- generation --

def sample_answerable(golden: list[dict]) -> list[dict]:
    pool = sorted((q for q in golden if q["answerable"]), key=lambda q: q["id"])
    return random.Random(SAMPLE_SEED).sample(pool, min(SAMPLE_SIZE, len(pool)))


async def judge_faithfulness(items: list[tuple[str, str, str, list[str]]]) -> tuple[list[tuple[str, float]], list[str]]:
    """Ragas faithfulness for (qid, question, answer, contexts) items, judged concurrently.

    Returns ([(qid, score), ...], errors). An answer the judge can't score is
    recorded as an error and skipped, instead of crashing the whole gate.
    """
    from openai import AsyncOpenAI
    from ragas.llms.base import llm_factory
    from ragas.metrics.collections import Faithfulness

    metric = Faithfulness(llm=llm_factory(rg.JUDGE_MODEL, client=AsyncOpenAI(),
                                          temperature=0, max_tokens=rg.JUDGE_MAX_TOKENS))
    gate = asyncio.Semaphore(rg.JUDGE_CONCURRENCY)

    async def one(qid: str, question: str, answer: str, contexts: list[str]):
        async with gate:
            try:
                result = await metric.ascore(user_input=question, response=rg.strip_markers(answer),
                                             retrieved_contexts=contexts)
                return qid, rg.clean(result.value), None
            except Exception as e:  # a judge failure, not a quality signal
                return qid, None, f"{qid}: {type(e).__name__}: {str(e)[:120]}"

    results = await asyncio.gather(*(one(*item) for item in items))
    scored = [(qid, value) for qid, value, _ in results if value is not None]
    errors = [err for _, _, err in results if err]
    return scored, errors


def check_generation(golden: list[dict]) -> tuple[dict, list[str]]:
    from src.pipeline import ask

    unanswerable = [q for q in golden if q["type"] == "unanswerable"]
    sample = sample_answerable(golden)

    start, totals = time.perf_counter(), {}
    not_refused = []
    for q in unanswerable:
        a = ask(q["q"], mode=GATE_MODE)
        add_latency(totals, a.latency_ms)
        if not a.abstained:
            not_refused.append(q["id"])
    log_time(f"trick questions ({len(unanswerable)} answered)", start, totals)

    answered, wrongly_refused, bad_citations, to_judge = 0, [], [], []
    start, totals = time.perf_counter(), {}
    for q in sample:
        a = ask(q["q"], mode=GATE_MODE)
        add_latency(totals, a.latency_ms)
        if a.abstained:
            wrongly_refused.append(q["id"])
            continue
        answered += 1
        if not validate_citations(a.text, num_contexts=len(a.contexts))["valid"]:
            bad_citations.append(q["id"])
        to_judge.append((q["id"], q["q"], a.text, [c.text for c in a.contexts]))

    log_time(f"sample answers ({len(sample)} answered)", start, totals)

    start = time.perf_counter()
    scored, judge_errors = asyncio.run(judge_faithfulness(to_judge)) if to_judge else ([], [])
    faith = [value for _, value in scored]
    low = sorted((value, qid) for qid, value in scored if value < LOW_FAITHFULNESS)
    log_time(f"judge ({len(to_judge)} answers graded)", start)
    judge_ok = len(judge_errors) <= MAX_JUDGE_ERROR_SHARE * max(len(to_judge), 1)

    scores = {
        "correct_refusals": 1 - len(not_refused) / len(unanswerable),
        "answered": answered / len(sample),
        "citations_valid": (answered - len(bad_citations)) / answered if answered else 0.0,
        # Too many unscorable answers means faithfulness is unknown: fail closed.
        "faithfulness": statistics.mean(faith) if (faith and judge_ok) else 0.0,
    }
    notes = [
        f"unanswerable questions it answered anyway: {', '.join(not_refused) or 'none'}",
        f"sampled questions it refused: {', '.join(wrongly_refused) or 'none'}",
        f"answers with invalid citations: {', '.join(bad_citations) or 'none'}",
        f"faithfulness judged on {len(faith)} answers (judge: {rg.JUDGE_MODEL})",
        f"low faithfulness (below {LOW_FAITHFULNESS}): "
        + (", ".join(f"{qid} ({value:.2f})" for value, qid in low) or "none"),
        f"judge errors: {len(judge_errors)} of {len(to_judge)}"
        + ("" if judge_ok else " - too many, so faithfulness is marked as failed"),
    ] + [f"  {err}" for err in judge_errors[:3]]
    return scores, notes


# ------------------------------------------------------------------ report --

def report(scores: dict, notes: list[str]) -> tuple[str, bool]:
    lines = [f"## RAG quality gate ({GATE_MODE})", "",
             "| Check | Score | Threshold | Result |", "|---|---|---|---|"]
    passed = True
    for name, value in scores.items():
        ok = value >= THRESHOLDS[name]
        passed &= ok
        lines.append(f"| {name} | {value:.2f} | {THRESHOLDS[name]:.2f} | {'PASS' if ok else '**FAIL**'} |")
    lines += ["", f"**{'PASSED' if passed else 'FAILED'}**", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines), passed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrieval-only", action="store_true", help="skip the paid generation checks")
    a = p.parse_args()

    golden = load_golden()
    remember_rerank_results(get_retriever(GATE_MODE))
    started = time.perf_counter()
    scores, notes = check_retrieval(golden)
    if not a.retrieval_only:
        try:
            gen_scores, gen_notes = check_generation(golden)
        except Exception as e:
            # Count a crash as a failure, but keep going so the report still prints.
            gen_scores = {k: 0.0 for k in ("correct_refusals", "answered", "citations_valid", "faithfulness")}
            gen_notes = [f"generation checks crashed ({type(e).__name__}: {str(e)[:200]}) - counted as failed"]
        scores.update(gen_scores)
        notes += gen_notes

    log_time("whole exam", started)
    notes.append("time taken: " + " · ".join(TIMINGS))

    text, passed = report(scores, notes)
    print("\n" + text)
    rr.OUTDIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text + "\n")
    # On GitHub Actions, also show the table on the run's summary page.
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
