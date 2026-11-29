import { useEffect, useRef, useState } from "react";
import { ArrowUp } from "./icons";

type Props = {
  onSubmit: (question: string) => void;
  placeholder: string;
  large?: boolean;
  autoFocus?: boolean;
  busy?: boolean;
};

/** Auto-growing question box. Enter sends, Shift+Enter adds a new line. */
export default function SearchBox({ onSubmit, placeholder, large, autoFocus, busy }: Props) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [value]);

  const send = () => {
    const q = value.trim();
    if (!q || busy) return;
    onSubmit(q);
    setValue("");
  };

  return (
    <div
      className={`group flex items-end gap-2 rounded-2xl border border-neutral-800 bg-neutral-950 shadow-[0_0_0_1px_rgba(255,255,255,0.02)] transition focus-within:border-accent/60 focus-within:ring-4 focus-within:ring-accent/10 ${
        large ? "p-3 pl-5" : "p-2 pl-4"
      }`}
    >
      <textarea
        ref={ref}
        rows={1}
        value={value}
        autoFocus={autoFocus}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            send();
          }
        }}
        placeholder={placeholder}
        aria-label="Your question"
        className={`max-h-[200px] flex-1 resize-none bg-transparent text-neutral-100 placeholder:text-neutral-500 focus:outline-none ${
          large ? "py-2 text-lg" : "py-1.5 text-[15px]"
        }`}
      />
      <button
        type="button"
        onClick={send}
        disabled={!value.trim() || busy}
        aria-label="Ask"
        className="grid size-9 shrink-0 place-items-center rounded-xl bg-accent text-white transition hover:brightness-110 disabled:bg-neutral-800 disabled:text-neutral-500"
      >
        <ArrowUp />
      </button>
    </div>
  );
}
