export type Source = {
  n: number;
  title: string;
  file: string;
  page: number;
  section: string;
  url: string;
  text: string;
};

export type AskResponse = {
  question: string;
  answer: string;
  abstained: boolean;
  sources: Source[];
  mode: string;
  latency_ms: Record<string, number>;
  tokens: number;
  top_score: number | null;
};

export type Mode = { id: string; label: string; note: string };

export type Meta = {
  corpus: { documents: number; pages: number };
  eval: {
    questions: number;
    recall_at_5: number;
    faithfulness: number;
    unanswerable_refused: string;
  };
  modes: Mode[];
  default_mode: string;
};

export type Turn = {
  id: number;
  question: string;
  mode: string;
  status: "loading" | "done" | "error";
  result?: AskResponse;
  error?: string;
};
