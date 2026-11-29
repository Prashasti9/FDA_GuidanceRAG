import type { AskResponse, Meta } from "./types";

/**
 * Demo build (npm run build:demo, used for GitHub Pages). Pages can't run the
 * Python API, so answers come from files saved by scripts/build_demo_data.py,
 * which runs the real pipeline. The normal build (npm run dev) is unaffected.
 */
export const DEMO = import.meta.env.VITE_DEMO === "1";
const DEMO_DIR = `${import.meta.env.BASE_URL}demo/`;
const DEMO_MISS =
  "This online demo only has saved answers for the suggested questions. Click New to see them, " +
  "or run the app locally to ask anything (see the README's Quick start).";

const normalize = (q: string) => q.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

let demoAnswers: Promise<AskResponse[]> | null = null;

/** The saved answers, fetched once. */
export function loadDemoAnswers(): Promise<AskResponse[]> {
  demoAnswers ??= fetch(`${DEMO_DIR}answers.json`)
    .then((res) => {
      if (!res.ok) throw new Error("Couldn't load the demo answers.");
      return res.json();
    })
    .then((data: { answers: AskResponse[] }) => data.answers);
  return demoAnswers;
}

const UNREACHABLE =
  "Can't reach the API. Is it running? Start it with: uvicorn api.server:app --port 8000";

async function readError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
  } catch {
    // not JSON; fall through
  }
  return `Server error (${res.status})`;
}

export async function fetchMeta(): Promise<Meta> {
  if (DEMO) {
    const res = await fetch(`${DEMO_DIR}meta.json`);
    if (!res.ok) throw new Error("Couldn't load the demo data.");
    return res.json();
  }
  let res: Response;
  try {
    res = await fetch("/api/meta");
  } catch {
    throw new Error(UNREACHABLE);
  }
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

export async function askQuestion(question: string, mode: string): Promise<AskResponse> {
  if (DEMO) {
    const saved = (await loadDemoAnswers()).find((a) => normalize(a.question) === normalize(question));
    await new Promise((resolve) => setTimeout(resolve, 600)); // a brief "searching" moment
    if (!saved) throw new Error(DEMO_MISS);
    return saved;
  }
  let res: Response;
  try {
    res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode }),
    });
  } catch {
    throw new Error(UNREACHABLE);
  }
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}
