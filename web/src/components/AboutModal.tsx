import { useEffect } from "react";
import type { Meta } from "../types";
import { Close } from "./icons";

type Props = { meta: Meta; onClose: () => void };

/** "How it's tested": the evaluation behind the answers, in plain words. */
export default function AboutModal({ meta, onClose }: Props) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const stats = [
    { value: `${Math.round(meta.eval.recall_at_5 * 100)}%`, label: "right page in the top 5 results" },
    { value: meta.eval.faithfulness.toFixed(2), label: "faithfulness to sources (0 to 1)" },
    { value: meta.eval.unanswerable_refused, label: "unanswerable questions refused" },
  ];

  return (
    <div className="fixed inset-0 z-50 grid place-items-center p-4" role="dialog" aria-modal="true" aria-label="How it's tested">
      <button type="button" aria-label="Close" onClick={onClose} className="absolute inset-0 bg-black/70 backdrop-blur-sm" />
      <div className="relative w-full max-w-lg rounded-2xl border border-neutral-800 bg-neutral-950 p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-white">How it's tested</h2>
            <p className="mt-1 text-sm text-neutral-400">
              Every change is checked against an {meta.eval.questions}-question exam before it ships.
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
        </div>

        <div className="mt-5 grid grid-cols-3 gap-2">
          {stats.map((s) => (
            <div key={s.label} className="rounded-xl border border-neutral-800 p-3">
              <div className="text-2xl font-semibold tracking-tight text-white">{s.value}</div>
              <div className="mt-1 text-xs leading-snug text-neutral-500">{s.label}</div>
            </div>
          ))}
        </div>

        <ol className="mt-5 space-y-3 text-sm leading-6 text-neutral-300">
          <li>
            <span className="text-white">Search two ways.</span> Meaning search and keyword search each pull 50
            passages from {meta.corpus.documents} FDA guidance documents ({meta.corpus.pages.toLocaleString()} pages).
          </li>
          <li>
            <span className="text-white">Rerank.</span> A second model reads all 50 next to your question and keeps
            the best 5.
          </li>
          <li>
            <span className="text-white">Write and check.</span> The answer may only use those 5 passages, and every
            sentence must cite one. If it can't, the app says the answer isn't in the documents.
          </li>
        </ol>

        <p className="mt-5 border-t border-neutral-900 pt-4 text-xs leading-5 text-neutral-500">
          Scores are for the default search mode. Each question is answered on its own; the app doesn't remember
          earlier questions. Not legal or regulatory advice.
        </p>
      </div>
    </div>
  );
}
