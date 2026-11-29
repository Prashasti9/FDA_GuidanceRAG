import type { ReactNode } from "react";

type Props = {
  text: string;
  sourceCount: number;
  onCite: (n: number) => void;
  onHover: (n: number | null) => void;
};

const INLINE = /(\*\*[^*]+\*\*|\[\d+\])/g;

/** Tuck citations against their sentence: "the change [2] ." -> "the change.[2]" */
const tidyCitations = (line: string) =>
  line
    .replace(/\s+((?:\[\d+\])+)/g, "$1")
    .replace(/((?:\[\d+\])+)\s*([.,;:!?])/g, "$2$1");

/** Turn the model's plain-text answer into paragraphs and lists with clickable [n] chips. */
export default function AnswerText({ text, sourceCount, onCite, onHover }: Props) {
  const inline = (line: string, key: string): ReactNode[] =>
    tidyCitations(line).split(INLINE).map((part, i) => {
      const cite = part.match(/^\[(\d+)\]$/);
      if (cite) {
        const n = Number(cite[1]);
        if (n < 1 || n > sourceCount) return part;
        return (
          <button
            key={`${key}-${i}`}
            type="button"
            onClick={() => onCite(n)}
            onMouseEnter={() => onHover(n)}
            onMouseLeave={() => onHover(null)}
            aria-label={`Source ${n}`}
            className="relative -top-px ml-0.5 inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-md bg-accent/15 px-1 align-middle text-[11px] leading-none font-semibold text-accent transition hover:bg-accent hover:text-white"
          >
            {n}
          </button>
        );
      }
      if (part.startsWith("**") && part.endsWith("**")) {
        return (
          <strong key={`${key}-${i}`} className="font-semibold text-white">
            {part.slice(2, -2)}
          </strong>
        );
      }
      return part;
    });

  // Group lines into paragraphs, bullet lists and numbered lists.
  const blocks: ReactNode[] = [];
  let list = null as { ordered: boolean; items: string[] } | null;
  const flush = () => {
    if (!list) return;
    const key = `list-${blocks.length}`;
    const items = list.items.map((item, i) => (
      <li key={i} className="pl-1">
        {inline(item, `${key}-${i}`)}
      </li>
    ));
    blocks.push(
      list.ordered ? (
        <ol key={key} className="list-decimal space-y-1.5 pl-5 marker:text-neutral-500">
          {items}
        </ol>
      ) : (
        <ul key={key} className="list-disc space-y-1.5 pl-5 marker:text-neutral-600">
          {items}
        </ul>
      ),
    );
    list = null;
  };

  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) {
      flush();
      continue;
    }
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    const numbered = line.match(/^\d+[.)]\s+(.*)$/);
    if (bullet || numbered) {
      const ordered = Boolean(numbered);
      if (list && list.ordered !== ordered) flush();
      if (!list) list = { ordered, items: [] };
      list.items.push((bullet ?? numbered)![1]);
      continue;
    }
    flush();
    blocks.push(<p key={`p-${blocks.length}`}>{inline(line, `p-${blocks.length}`)}</p>);
  }
  flush();

  return <div className="space-y-3 text-[16px] leading-7 text-neutral-200">{blocks}</div>;
}
