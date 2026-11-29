"""Build data/doc_titles.json: a readable title for every guidance PDF.

The corpus files are named by FDA media id (fda_106935.pdf), which means
nothing to a reader. Each guidance prints its title on the cover page, above
the words "Guidance for Industry", so we read it from page 1 of the parsed
text.

    python -m scripts.build_doc_titles
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARSED = ROOT / "data" / "parsed.jsonl"
OUT = ROOT / "data" / "doc_titles.json"

# Lines on a cover page that are never part of the title.
NOISE = re.compile(
    r"^(contains nonbinding recommendations|draft\b.*not for implementation|draft guidance"
    r"|\d{3,6}\s*(dft|draft|fnl|final)?\.?\s*(doc|docx)?|draft|revision \d+|\d{1,2}/\d{1,2}/\d{2,4}"
    r"|\d+\s*(rev)?(dft|fnl)\b.*|.*\.docx?$|i+|\d+|_+|https?://.*|`)$",
    re.IGNORECASE,
)
# The title ends where one of these starts.
STOP = re.compile(
    r"^(guidance for industry|guidance for|guidance$|draft guidance|this guidance|u\.s\. department"
    r"|additional copies|comments and suggestions|for questions|questions and answers$|center for )",
    re.IGNORECASE,
)


# A few covers don't follow the usual layout (a notice printed before the
# cover, the title below the agency block, a file path in the header), so
# their titles are set by hand from the cover page.
OVERRIDES = {
    "fda_132674.pdf": "Transdermal and Topical Delivery Systems: Product Development and Quality Considerations",
    "fda_70788.pdf": "Container Closure Systems for Packaging Human Drugs and Biologics: Chemistry, Manufacturing, and Controls Documentation",
    "fda_70809.pdf": "Environmental Assessment of Human Drug and Biologics Applications",
    "fda_70857.pdf": "Nasal Spray and Inhalation Solution, Suspension, and Spray Drug Products: Chemistry, Manufacturing, and Controls Documentation",
}


def title_from_cover(text: str) -> str:
    lines = []
    for raw in text.split("\n"):
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        if STOP.match(line):
            # "Questions and Answers" is often the end of a real title.
            if line.lower().startswith("questions and answers") and lines:
                lines.append(line)
            if lines:
                break
            continue
        if NOISE.match(line):
            continue
        lines.append(line)
        if len(lines) >= 8:
            break
    title = re.sub(r"\s+", " ", " ".join(lines)).strip(" :-–—")
    title = re.sub(r"\s+([:,])", r"\1", title)
    title = re.sub(r"(\w)- (\w)", r"\1-\2", title)  # "Physical- Chemical" -> "Physical-Chemical"
    return title


def main() -> None:
    covers = {}
    for line in PARSED.open(encoding="utf-8"):
        rec = json.loads(line)
        if int(rec["page"]) == 1 and rec["source"] not in covers:
            covers[rec["source"]] = rec["text"]

    titles = {src: OVERRIDES.get(src) or title_from_cover(text) or src
              for src, text in sorted(covers.items())}
    OUT.write_text(json.dumps(titles, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(titles)} titles to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
