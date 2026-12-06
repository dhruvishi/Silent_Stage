"use client";

import { useEffect, useRef } from "react";
import type { TimelineItem } from "@/lib/types";

export interface TrackLine {
  text: string;
  gloss: string[];
  items: TimelineItem[];
  time?: [number, number];
}

const fmt = (s: number) => `${Math.floor(s / 60)}:${Math.floor(s % 60).toString().padStart(2, "0")}`;

export default function GlossTrack({ lines, activeLine, frame }: { lines: TrackLine[]; activeLine: number; frame: number }) {
  const listRef = useRef<HTMLOListElement>(null);

  // Follow along through long songs: keep the active line in view
  // (scrolls the list only, never the page).
  useEffect(() => {
    const list = listRef.current;
    const item = list?.children[activeLine] as HTMLElement | undefined;
    if (!list || !item) return;
    const top = item.offsetTop - list.clientHeight / 2 + item.clientHeight / 2;
    list.scrollTo({ top, behavior: "smooth" });
  }, [activeLine]);

  return (
    <ol ref={listRef} className="relative flex max-h-[22rem] flex-col gap-1 overflow-y-auto pr-1">
      {lines.map((line, i) => {
        const lineActive = i === activeLine;
        return (
          <li
            key={i}
            className={`rounded-2xl px-3 py-3 transition-colors ${lineActive ? "bg-paper shadow-sm" : ""}`}
          >
            <p className={`mb-2 flex items-baseline gap-2 text-[15px] ${lineActive ? "text-ink" : "text-ink-soft"}`}>
              {line.time && <span className="font-mono text-xs text-ink-faint">{fmt(line.time[0])}</span>}
              <span>{line.text}</span>
            </p>
            <div className="flex flex-wrap gap-1.5">
              {line.items.length === 0 && <span className="text-[13px] text-ink-faint">nothing to sign</span>}
              {line.items.map((item, k) => {
                const active = lineActive && frame >= item.start && frame <= item.end;
                const spelled = item.kind === "fingerspelled";
                return (
                  <span
                    key={k}
                    title={spelled ? "Fingerspelled" : item.kind === "recorded" ? "Recorded sign" : "Sign"}
                    className={`rounded-full px-2.5 py-0.5 font-mono text-[12px] font-medium tracking-wide transition-colors ${
                      active
                        ? "bg-accent text-white"
                        : spelled
                          ? "text-ink-soft shadow-[inset_0_0_0_1px_var(--ink-faint)]"
                          : "bg-ink text-white"
                    }`}
                  >
                    {item.sign}
                  </span>
                );
              })}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
