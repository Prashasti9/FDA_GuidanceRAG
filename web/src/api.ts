import type { AskResponse, Meta } from "./types";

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
