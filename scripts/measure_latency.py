"""True warm per-query latency, measured inside one process.

compare_modes.py starts a fresh process per run, so the cross-encoder's
~10s weight load lands inside its first (and only) query. During the eval
sweep the model loads once and amortises across the whole golden set, so
that number badly overstates real per-query cost. This warms each mode,
then times N queries, and reports the median.
"""
import statistics
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from src.config import RETRIEVAL_MODES, get_retriever  # noqa: E402

QUERIES = [
    "What are the stability testing requirements for drug substances?",
    "When must a manufacturing change be reported in an annual report?",
    "What does 21 CFR 314.70 require for supplements?",
    "How should container closure systems be qualified?",
    "What information belongs in a drug master file?",
]


def main() -> None:
    modes = sys.argv[1:] or list(RETRIEVAL_MODES)
    print(f"{'mode':<24} {'cold ms':>9} {'warm median':>12} {'warm p95':>10}")
    print("-" * 58)

    for mode in modes:
        r = get_retriever(mode)

        t0 = time.perf_counter()
        r.retrieve(QUERIES[0], k=5)          # cold: includes any lazy load
        cold = (time.perf_counter() - t0) * 1000

        times = []
        for q in QUERIES * 3:                # 15 warm queries
            t0 = time.perf_counter()
            r.retrieve(q, k=5)
            wall = (time.perf_counter() - t0) * 1000
            # Prefer the retriever's own split: it excludes rate-limit waits
            # (Cohere trial keys), which are a property of the key, not the model.
            split = getattr(r, "last_latency_ms", None)
            times.append(sum(split.values()) if split else wall)

        times.sort()
        p95 = times[int(len(times) * 0.95) - 1]
        print(f"{mode:<24} {cold:>9.0f} {statistics.median(times):>12.0f} {p95:>10.0f}")


if __name__ == "__main__":
    main()
