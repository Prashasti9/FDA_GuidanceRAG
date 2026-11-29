import { useCallback, useEffect, useRef, useState } from "react";
import { DEMO, askQuestion, fetchMeta, loadDemoAnswers } from "./api";
import type { Meta, Source, Turn } from "./types";
import AboutModal from "./components/AboutModal";
import ModePicker from "./components/ModePicker";
import SearchBox from "./components/SearchBox";
import SourcePanel from "./components/SourcePanel";
import TurnView from "./components/TurnView";
import { Logo, Plus } from "./components/icons";

// Starter questions: the first three are answered and the last is correctly
// refused in our evaluation (see eval/results/).
const SUGGESTIONS = [
  "What type of supplement is generally required for major manufacturing changes in drug products?",
  "What should be done if multiple visible particulates are found within a single container?",
  "What action does the FDA take if a Drug Master File is found to be incomplete during the completeness assessment?",
  "What does ICH Q7 require for equipment cleaning?",
];

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [mode, setMode] = useState("hybrid_rerank");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [openSource, setOpenSource] = useState<Source | null>(null);
  const [showAbout, setShowAbout] = useState(false);
  const [suggestions, setSuggestions] = useState(SUGGESTIONS);
  const lastTurnRef = useRef<HTMLDivElement>(null);
  const nextId = useRef(1);

  useEffect(() => {
    fetchMeta()
      .then((m) => {
        setMeta(m);
        setMode(m.default_mode);
      })
      .catch((e: Error) => setMetaError(e.message));
    // In the demo, offer exactly the questions that have saved answers.
    if (DEMO) loadDemoAnswers().then((answers) => setSuggestions(answers.map((a) => a.question))).catch(() => {});
  }, []);

  useEffect(() => {
    lastTurnRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [turns.length]);

  const busy = turns.some((t) => t.status === "loading");

  const submit = useCallback(
    async (question: string) => {
      const id = nextId.current++;
      setTurns((ts) => [...ts, { id, question, mode, status: "loading" }]);
      try {
        const result = await askQuestion(question, mode);
        setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, status: "done", result } : t)));
      } catch (e) {
        const error = e instanceof Error ? e.message : String(e);
        setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, status: "error", error } : t)));
      }
    },
    [mode],
  );

  const reset = () => {
    setTurns([]);
    setOpenSource(null);
  };

  const modes = meta?.modes ?? [];
  const documents = meta?.corpus.documents ?? 0;
  const home = turns.length === 0;

  return (
    <div className="min-h-dvh bg-black">
      {/* Top bar */}
      <header className="sticky top-0 z-20 border-b border-neutral-900/80 bg-black/80 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-5xl items-center gap-3 px-4 sm:px-6">
          <button type="button" onClick={reset} className="flex items-center gap-2.5" aria-label="Home">
            <Logo />
            <span className="whitespace-nowrap text-[15px] font-semibold tracking-tight text-white">FDA GuidanceRAG</span>
          </button>
          <div className="ml-auto flex items-center gap-2">
            {!home && (
              <button
                type="button"
                onClick={reset}
                className="hidden items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm text-neutral-400 transition hover:bg-neutral-900 hover:text-white sm:flex"
              >
                <Plus className="size-3.5" /> New
              </button>
            )}
            {meta && (
              <button
                type="button"
                onClick={() => setShowAbout(true)}
                className="hidden rounded-lg px-3 py-1.5 text-sm text-neutral-400 transition hover:bg-neutral-900 hover:text-white sm:block"
              >
                How it's tested
              </button>
            )}
            {DEMO ? (
              <span className="rounded-lg border border-accent/40 bg-accent/10 px-3 py-1.5 text-sm text-accent">Demo</span>
            ) : (
              modes.length > 0 && <ModePicker modes={modes} value={mode} onChange={setMode} />
            )}
          </div>
        </div>
      </header>

      {DEMO && (
        <div className="border-b border-neutral-900 bg-neutral-950 px-4 py-2 text-center text-xs text-neutral-400">
          Online demo: these are saved answers produced by the real system. Pick a suggested question, or{" "}
          <a href="https://github.com/Prashasti9/FDA_GuidanceRAG#-quick-start" className="text-accent hover:underline">
            run it locally
          </a>{" "}
          to ask anything.
        </div>
      )}

      {metaError && (
        <div className="mx-auto mt-4 max-w-3xl px-4 sm:px-6">
          <div className="rounded-xl border border-neutral-800 bg-neutral-950 px-4 py-3 text-sm text-neutral-400">
            {metaError}
          </div>
        </div>
      )}

      {home ? (
        /* Home: one big question box, starter questions, proof points */
        <main className="mx-auto flex min-h-[calc(100dvh-3.5rem)] max-w-3xl flex-col justify-center px-4 pb-24 sm:px-6">
          <div className="mb-8 text-center">
            <p className="mb-4 hidden items-center gap-2 rounded-full border border-neutral-800 px-3 py-1 text-xs text-neutral-400 sm:inline-flex">
              <span className="size-1.5 rounded-full bg-accent" />
              Answers cite the exact page, or say "not in the documents"
            </p>
            <h1 className="text-4xl font-semibold tracking-tight text-white sm:text-5xl">
              Ask the FDA's CMC guidance.
            </h1>
            <p className="mx-auto mt-4 max-w-xl text-[15px] leading-7 text-neutral-400">
              Chemistry, manufacturing and controls rules for drugs, answered from {documents || "the"} official
              guidance documents with a source for every sentence.
            </p>
          </div>

          <SearchBox onSubmit={submit} placeholder="Ask a question about FDA CMC guidance…" large autoFocus busy={busy} />

          <div className="mt-4 flex flex-wrap justify-center gap-2">
            {suggestions.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => submit(q)}
                className="max-w-full truncate rounded-full border border-neutral-800 px-3.5 py-1.5 text-[13px] text-neutral-400 transition hover:border-neutral-700 hover:text-white sm:max-w-[22rem]"
                title={q}
              >
                {q}
              </button>
            ))}
          </div>

          {meta && (
            <dl className="mt-14 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-neutral-900 bg-neutral-900 sm:grid-cols-4">
              {[
                { v: String(meta.corpus.documents), l: "FDA guidance documents" },
                { v: meta.corpus.pages.toLocaleString(), l: "pages searched" },
                { v: `${Math.round(meta.eval.recall_at_5 * 100)}%`, l: "right page in top 5" },
                { v: meta.eval.unanswerable_refused, l: "trick questions refused" },
              ].map((s) => (
                <div key={s.l} className="bg-black px-4 py-4 text-center">
                  <dt className="sr-only">{s.l}</dt>
                  <dd className="text-xl font-semibold tracking-tight text-white">{s.v}</dd>
                  <dd className="mt-0.5 text-xs text-neutral-500">{s.l}</dd>
                </div>
              ))}
            </dl>
          )}
        </main>
      ) : (
        /* Thread: each question with its sources and answer, newest at the bottom */
        <>
          <main className="mx-auto max-w-3xl space-y-14 px-4 pb-48 pt-10 sm:px-6">
            {turns.map((t, i) => (
              <div key={t.id} ref={i === turns.length - 1 ? lastTurnRef : undefined} className="scroll-mt-20">
                {i > 0 && <div className="mb-14 border-t border-neutral-900" />}
                <TurnView turn={t} modes={modes} documents={documents} onOpenSource={setOpenSource} />
              </div>
            ))}
          </main>
          <div className="fixed inset-x-0 bottom-0 z-10 bg-gradient-to-t from-black via-black to-transparent pb-5 pt-10">
            <div className="mx-auto max-w-3xl px-4 sm:px-6">
              <SearchBox
                onSubmit={submit}
                placeholder={DEMO ? "Ask one of the suggested questions…" : "Ask another question…"}
                busy={busy}
              />
              <p className="mt-2 text-center text-[11px] text-neutral-600">
                Each question is answered on its own. Answers come only from FDA guidance documents and are not
                legal advice.
              </p>
            </div>
          </div>
        </>
      )}

      {openSource && <SourcePanel source={openSource} onClose={() => setOpenSource(null)} />}
      {showAbout && meta && <AboutModal meta={meta} onClose={() => setShowAbout(false)} />}
    </div>
  );
}
