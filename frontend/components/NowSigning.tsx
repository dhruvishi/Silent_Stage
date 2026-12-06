import type { TimelineItem } from "@/lib/types";

/** Caption under the stage: the sign (or letter) being performed now. */
export default function NowSigning({ item, frame }: { item: TimelineItem | null; frame: number }) {
  if (!item) return <p className="text-[15px] text-ink-faint">The current sign shows here.</p>;
  if (item.kind === "fingerspelled" && item.letters?.length) {
    return (
      <p className="flex items-baseline gap-3" aria-live="polite">
        <span className="flex gap-0.5 font-mono text-2xl font-medium tracking-[0.12em]">
          {item.letters.map((l, i) => {
            const active = frame >= l.start && frame <= l.end;
            const done = frame > l.end;
            return (
              <span key={i} className={active ? "text-accent" : done ? "text-ink" : "text-ink/25"}>
                {l.letter}
              </span>
            );
          })}
        </span>
        <span className="text-[13px] text-ink-faint">fingerspelling</span>
      </p>
    );
  }
  return (
    <p className="flex items-baseline gap-3" aria-live="polite">
      <span className="text-2xl font-medium tracking-[-0.01em]">{item.sign}</span>
      <span className="text-[13px] text-ink-faint">{item.kind === "recorded" ? "recorded sign" : "sign"}</span>
    </p>
  );
}
