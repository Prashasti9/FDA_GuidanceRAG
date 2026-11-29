"""Save real answers for the online demo (web/public/demo/).

GitHub Pages can only serve static files, so the online demo can't run the
Python pipeline. Instead, this script runs the real pipeline once on a few
questions and saves the API's exact JSON responses. The demo build of the
React app (VITE_DEMO=1) reads these files instead of calling the API, so
every answer it shows is genuine output from this system.

    python -m scripts.build_demo_data     # 8 questions, a few cents of OpenAI usage

Re-run it whenever the pipeline changes, so the demo stays truthful.
"""
import json
from datetime import date
from pathlib import Path

from api.server import AskRequest, ask_question, meta

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "public" / "demo"

# Six answerable questions and two the documents cannot answer, all taken
# word for word from the golden set (eval/golden.jsonl).
QUESTIONS = [
    "What type of supplement is generally required for major manufacturing changes in drug products?",   # q020
    "What should be done if multiple visible particulates are found within a single container?",         # q033
    "What action does the FDA take if a Drug Master File is found to be incomplete during the completeness assessment?",  # q008
    "What information must be included in a supplement filed under PAC-ATLS regarding a new analytical testing laboratory site?",  # q043
    "What information must be included in an amendment when changing the primary API supplier?",          # q049
    "What types of assessments should an applicant conduct when incorporating a PCID into an already approved solid oral dosage form?",  # q030
    "What does ICH Q7 require for equipment cleaning?",                                                   # m001 (not in the corpus)
    "What are FDA's CMC recommendations for 3D-printed (additively manufactured) tablets?",               # m006 (not in the corpus)
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    info = meta()
    answers = []
    for i, question in enumerate(QUESTIONS, 1):
        print(f"[{i}/{len(QUESTIONS)}] {question[:80]}", flush=True)
        answers.append(ask_question(AskRequest(question=question, mode=info["default_mode"])))

    (OUT / "meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (OUT / "answers.json").write_text(
        json.dumps({"generated": date.today().isoformat(), "answers": answers}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    refused = sum(a["abstained"] for a in answers)
    print(f"Saved {len(answers)} answers ({refused} refusals) to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
