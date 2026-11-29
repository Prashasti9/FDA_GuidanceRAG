import type { Source } from "../types";

type Props = {
  source: Source;
  highlighted: boolean;
  onOpen: () => void;
  onHover: (n: number | null) => void;
};

/** A compact, clickable card for one retrieved passage. */
export default function SourceCard({ source, highlighted, onOpen, onHover }: Props) {
  return (
    <button
      type="button"
      onClick={onOpen}
      onMouseEnter={() => onHover(source.n)}
      onMouseLeave={() => onHover(null)}
      className={`flex h-full flex-col justify-between gap-3 rounded-xl border p-3 text-left transition ${
        highlighted
          ? "border-accent/70 bg-accent/10"
          : "border-neutral-800 bg-neutral-950 hover:border-neutral-700 hover:bg-neutral-900"
      }`}
    >
      <span className="line-clamp-3 text-[13px] leading-snug text-neutral-200">{source.title}</span>
      <span className="flex items-center gap-2 whitespace-nowrap text-[11px] text-neutral-500">
        <span
          className={`grid size-[18px] place-items-center rounded-md text-[10px] font-semibold ${
            highlighted ? "bg-accent text-white" : "bg-neutral-800 text-neutral-300"
          }`}
        >
          {source.n}
        </span>
        <span>p. {source.page}</span>
      </span>
    </button>
  );
}
