import { useEffect } from "react";
import type { Source } from "../types";
import { Close, External } from "./icons";

type Props = { source: Source; onClose: () => void };

/** Side panel with the full passage the answer was built from. */
export default function SourcePanel({ source, onClose }: Props) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-40 flex justify-end" role="dialog" aria-modal="true" aria-label="Source passage">
      <button type="button" aria-label="Close" onClick={onClose} className="absolute inset-0 bg-black/60 backdrop-blur-[2px]" />
      <aside className="relative flex h-full w-full max-w-xl flex-col border-l border-neutral-800 bg-neutral-950 shadow-2xl">
        <header className="flex items-start gap-3 border-b border-neutral-900 p-5">
          <span className="mt-0.5 grid size-6 shrink-0 place-items-center rounded-md bg-accent text-xs font-semibold text-white">
            {source.n}
          </span>
          <div className="min-w-0 flex-1">
            <h2 className="text-[15px] font-semibold leading-snug text-white">{source.title}</h2>
            <p className="mt-1 text-xs text-neutral-500">
              Page {source.page}
              {source.section && <> · {source.section}</>}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-lg p-1.5 text-neutral-500 transition hover:bg-neutral-900 hover:text-white"
          >
            <Close />
          </button>
        </header>
        <div className="flex-1 overflow-y-auto p-5">
          <p className="mb-3 text-[11px] font-medium uppercase tracking-wider text-neutral-500">Passage used for the answer</p>
          <p className="whitespace-pre-line text-[14px] leading-7 text-neutral-300">{source.text}</p>
        </div>
        <footer className="flex items-center justify-between border-t border-neutral-900 p-4 text-xs text-neutral-500">
          <span className="truncate">{source.file}</span>
          <a
            href={source.url}
            target="_blank"
            rel="noreferrer"
            className="flex shrink-0 items-center gap-1.5 rounded-lg border border-neutral-800 px-3 py-1.5 text-neutral-300 transition hover:border-accent/60 hover:text-white"
          >
            Open on fda.gov <External />
          </a>
        </footer>
      </aside>
    </div>
  );
}
