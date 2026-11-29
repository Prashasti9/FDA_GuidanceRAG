import { useEffect, useState } from "react";
import type { Mode, Source, Turn } from "../types";
import AnswerText from "./AnswerText";
import SourceCard from "./SourceCard";
import { Alert, Books, Copy, ShieldOff, Sparkle } from "./icons";

type Props = {
  turn: Turn;
  modes: Mode[];
  documents: number;
  onOpenSource: (source: Source) => void;
};

function SectionLabel({ icon, children }: { icon: React.ReactNode; children: React.ReactNode }) {
  return (
    <div className="mb-3 flex items-center gap-2 text-[13px] font-medium text-neutral-400">
      <span className="text-neutral-500">{icon}</span>
      {children}
    </div>
  );
}

function Loading({ documents }: { documents: number }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <div>
      <div className="mb-5 flex items-center gap-2.5 text-sm text-neutral-400">
        <span className="relative flex size-2">
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-accent opacity-60" />
          <span className="relative inline-flex size-2 rounded-full bg-accent" />
        </span>
        Searching {documents || "the"} documents and writing a cited answer
        <span className="tabular-nums text-neutral-600">{seconds}s</span>
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
        {Array.from({ length: 5 }, (_, i) => (
          <div key={i} className="h-[92px] animate-pulse rounded-xl border border-neutral-900 bg-neutral-950" />
        ))}
      </div>
      <div className="mt-6 space-y-2.5">
        {[92, 100, 76].map((w) => (
          <div key={w} className="h-3.5 animate-pulse rounded bg-neutral-900" style={{ width: `${w}%` }} />
        ))}
      </div>
    </div>
  );
}

/** One question and its answer: sources first, then the cited answer (Perplexity-style). */
export default function TurnView({ turn, modes, documents, onOpenSource }: Props) {
  const [hovered, setHovered] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const r = turn.result;

  const totalSeconds = r ? Object.values(r.latency_ms).reduce((a, b) => a + b, 0) / 1000 : 0;
  const modeLabel = modes.find((m) => m.id === (r?.mode ?? turn.mode))?.label ?? turn.mode;

  const copy = async () => {
    if (!r) return;
    await navigator.clipboard.writeText(r.answer);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <article className="scroll-mt-24">
      <h2 className="mb-6 text-2xl font-semibold leading-snug tracking-tight text-white">{turn.question}</h2>

      {turn.status === "loading" && <Loading documents={documents} />}

      {turn.status === "error" && (
        <div className="flex gap-3 rounded-xl border border-neutral-800 bg-neutral-950 p-4 text-sm">
          <Alert className="size-5 shrink-0 text-neutral-400" />
          <div>
            <p className="font-medium text-neutral-200">Couldn't get an answer</p>
            <p className="mt-1 text-neutral-500">{turn.error}</p>
          </div>
        </div>
      )}

      {r && r.abstained && (
        <div className="flex gap-4 rounded-xl border border-neutral-800 bg-neutral-950 p-5">
          <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-accent/10 text-accent">
            <ShieldOff />
          </span>
          <div>
            <p className="font-medium text-white">Not in the documents</p>
            <p className="mt-1 text-sm leading-6 text-neutral-400">
              None of the {documents || ""} FDA guidance documents answers this, so it won't guess. Try a more
              specific question, or one about a topic the collection covers.
            </p>
          </div>
        </div>
      )}

      {r && !r.abstained && (
        <>
          <section className="mb-8">
            <SectionLabel icon={<Books />}>Sources</SectionLabel>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
              {r.sources.map((s) => (
                <SourceCard
                  key={s.n}
                  source={s}
                  highlighted={hovered === s.n}
                  onOpen={() => onOpenSource(s)}
                  onHover={setHovered}
                />
              ))}
            </div>
          </section>

          <section>
            <SectionLabel icon={<Sparkle />}>Answer</SectionLabel>
            <AnswerText
              text={r.answer}
              sourceCount={r.sources.length}
              onHover={setHovered}
              onCite={(n) => {
                const s = r.sources.find((x) => x.n === n);
                if (s) onOpenSource(s);
              }}
            />
          </section>
        </>
      )}

      {r && (
        <footer className="mt-6 flex flex-wrap items-center gap-x-3 gap-y-2 text-xs text-neutral-500">
          <span>{modeLabel}</span>
          <span className="text-neutral-700">·</span>
          <span className="tabular-nums">{totalSeconds.toFixed(1)} s</span>
          <span className="text-neutral-700">·</span>
          <span className="tabular-nums">{r.tokens.toLocaleString()} tokens</span>
          {!r.abstained && (
            <button
              type="button"
              onClick={copy}
              className="ml-auto flex items-center gap-1.5 rounded-lg px-2 py-1 text-neutral-400 transition hover:bg-neutral-900 hover:text-white"
            >
              <Copy /> {copied ? "Copied" : "Copy answer"}
            </button>
          )}
        </footer>
      )}
    </article>
  );
}
