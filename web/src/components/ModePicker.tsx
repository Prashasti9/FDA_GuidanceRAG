import { useEffect, useRef, useState } from "react";
import type { Mode } from "../types";
import { Check, ChevronDown } from "./icons";

type Props = { modes: Mode[]; value: string; onChange: (id: string) => void };

/** Drop-down to choose which search stack answers the question. */
export default function ModePicker({ modes, value, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const current = modes.find((m) => m.id === value);

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-haspopup="listbox"
        aria-expanded={open}
        className="flex items-center gap-2 whitespace-nowrap rounded-lg border border-neutral-800 px-3 py-1.5 text-sm text-neutral-300 transition hover:border-neutral-700 hover:text-white"
      >
        <span className="hidden text-neutral-500 sm:inline">Search:</span>
        {current?.label ?? value}
        <ChevronDown className="size-3.5 text-neutral-500" />
      </button>
      {open && (
        <ul
          role="listbox"
          className="absolute right-0 z-30 mt-2 w-72 overflow-hidden rounded-xl border border-neutral-800 bg-neutral-950 p-1 shadow-2xl shadow-black"
        >
          {modes.map((m) => (
            <li key={m.id}>
              <button
                type="button"
                role="option"
                aria-selected={m.id === value}
                onClick={() => {
                  onChange(m.id);
                  setOpen(false);
                }}
                className="flex w-full items-start gap-3 rounded-lg px-3 py-2 text-left transition hover:bg-neutral-900"
              >
                <span className="mt-0.5 flex w-4 shrink-0 text-accent">{m.id === value && <Check />}</span>
                <span>
                  <span className="block text-sm text-neutral-100">{m.label}</span>
                  <span className="block text-xs text-neutral-500">{m.note}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
