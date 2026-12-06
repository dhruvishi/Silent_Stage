"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { API_URL, getInfo, transcribeAudio, translateText } from "@/lib/api";
import type { Animation, ApiInfo, Segment, TimelineItem } from "@/lib/types";
import type { AvatarChoice } from "./avatar/types";
import GlossTrack, { type TrackLine } from "./GlossTrack";
import NowSigning from "./NowSigning";

const AvatarStage = dynamic(() => import("./AvatarStage"), {
  ssr: false,
  loading: () => <div className="grid h-full place-items-center text-sm text-ink-faint">Setting the stage…</div>,
});

type Mode = "text" | "audio" | "mic";

/** Stage backdrops: soft, flat colours, like a studio paper sweep. */
const BACKDROPS = [
  { name: "Sand", color: "#f3ece0" },
  { name: "Sky", color: "#e6edf6" },
  { name: "Blush", color: "#f6e6e0" },
  { name: "Sage", color: "#e5ebe2" },
  { name: "Night", color: "#1d1f24" },
] as const;

const SAMPLE = `Hello, Silent Stage!
Tonight we dance under the lights.
Can you feel the music?
I love you. Thank you!`;

type Result =
  | { kind: "text"; engine: string; lines: TrackLine[]; animation: Animation }
  | { kind: "audio"; engine: string; segments: Segment[]; audioUrl: string; transcript: string };

function activeItem(timeline: TimelineItem[] | undefined, frame: number) {
  return timeline?.find((t) => frame >= t.start && frame <= t.end) ?? null;
}

export default function Studio() {
  const [info, setInfo] = useState<ApiInfo | null>(null);
  const [offline, setOffline] = useState(false);
  const [mode, setMode] = useState<Mode>("text");
  const [text, setText] = useState(SAMPLE);
  const [speed, setSpeed] = useState(1);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);

  const [animation, setAnimation] = useState<Animation | null>(null);
  const [playId, setPlayId] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [segmentIndex, setSegmentIndex] = useState(-1);

  const audioRef = useRef<HTMLAudioElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const [avatar, setAvatar] = useState<AvatarChoice>({ kind: "realistic" });
  const [avatarStatus, setAvatarStatus] = useState<{ loading: boolean; error?: string }>({ loading: true });
  const avatarFileRef = useRef<HTMLInputElement>(null);
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [backdrop, setBackdrop] = useState<(typeof BACKDROPS)[number]>(BACKDROPS[0]);

  const play = useCallback((anim: Animation) => {
    setAnimation(anim);
    setFrame(0);
    setPlayId((n) => n + 1);
    setPlaying(true);
  }, []);

  // Greet the visitor once the backend answers.
  useEffect(() => {
    let cancelled = false;
    getInfo()
      .then(async (i) => {
        if (cancelled) return;
        setInfo(i);
        const hello = await translateText("Hello!", 1);
        if (!cancelled) play(hello.animation);
      })
      .catch(() => !cancelled && setOffline(true));
    return () => {
      cancelled = true;
    };
  }, [play]);

  const run = async (label: string, job: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    try {
      await job();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const translate = () =>
    run("Translating", async () => {
      const res = await translateText(text, speed);
      const lines: TrackLine[] = res.lines.map((line, i) => ({
        text: line.text,
        gloss: line.gloss,
        items: res.animation.timeline.filter((t) => t.line === i),
      }));
      setResult((prev) => {
        if (prev?.kind === "audio") URL.revokeObjectURL(prev.audioUrl);
        return { kind: "text", engine: res.engine, lines, animation: res.animation };
      });
      setSegmentIndex(-1);
      play(res.animation);
    });

  const transcribe = (blob: Blob, filename: string) =>
    run("Transcribing with Whisper (a full song can take a minute or two)", async () => {
      const res = await transcribeAudio(blob, filename, speed);
      if (!res.segments.length) throw new Error("No speech or lyrics were recognised in that audio.");
      setResult((prev) => {
        if (prev?.kind === "audio") URL.revokeObjectURL(prev.audioUrl);
        return {
          kind: "audio",
          engine: res.engine,
          segments: res.segments,
          audioUrl: URL.createObjectURL(blob),
          transcript: res.text,
        };
      });
      setAnimation(null);
      setPlaying(false);
      setSegmentIndex(-1);
    });

  // Keep the avatar in sync with the audio: sign each segment when it starts.
  const segments = result?.kind === "audio" ? result.segments : null;
  useEffect(() => {
    if (!segments) return;
    let raf = 0;
    let current = -2;
    const loop = () => {
      const audio = audioRef.current;
      if (audio) {
        const t = audio.currentTime;
        const idx = segments.findIndex((s) => t >= s.start && t < s.end);
        if (idx !== current) {
          current = idx;
          setSegmentIndex(idx);
          if (idx >= 0) play(segments[idx].animation);
        }
        setPlaying(!audio.paused);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [segments, play]);

  const startRecording = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
        const ext = blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm";
        transcribe(blob, `recording.${ext}`);
      };
      rec.start();
      recorder.current = rec;
      setRecording(true);
      setRecordSeconds(0);
    } catch {
      setError("Microphone access was blocked. Allow it in your browser and try again.");
    }
  };

  const stopRecording = () => {
    recorder.current?.stop();
    recorder.current = null;
    setRecording(false);
  };

  useEffect(() => {
    if (!recording) return;
    const id = setInterval(() => setRecordSeconds((s) => s + 1), 1000);
    return () => clearInterval(id);
  }, [recording]);

  const track = useMemo(() => {
    if (!result) return { lines: [] as TrackLine[], activeLine: -1 };
    if (result.kind === "text") {
      const item = activeItem(result.animation.timeline, frame);
      return { lines: result.lines, activeLine: item?.line ?? -1 };
    }
    return {
      lines: result.segments.map((s) => ({
        text: s.text,
        gloss: s.gloss,
        items: s.animation.timeline,
        time: [s.start, s.end] as [number, number],
      })),
      activeLine: segmentIndex,
    };
  }, [result, frame, segmentIndex]);

  const current = activeItem(animation?.timeline, frame);
  const audioMode = result?.kind === "audio";

  return (
    <div id="top">
      <section className="mx-auto max-w-3xl px-5 pb-12 pt-20 text-center sm:px-8 sm:pt-24">
        <h1 className="text-[56px] font-medium leading-[0.95] tracking-[-0.05em] sm:text-[88px]">Silent Stage</h1>
        <p className="mx-auto mt-6 max-w-xl text-lg leading-relaxed text-ink-soft sm:text-[21px]">
          Lyrics and speech, signed in American Sign Language by a 3D performer. Type a line, upload a song or sing
          into the mic.
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <a href="#studio" className="pill-accent">
            Try it below
          </a>
          <a href="#how" className="pill-soft">
            How it works
          </a>
        </div>
      </section>

      <section id="studio" aria-label="Studio" className="mx-auto max-w-6xl px-5 sm:px-8">
        {offline && (
          <div role="alert" className="mb-5 rounded-2xl bg-[#fdeee8] px-5 py-4 text-[15px] leading-relaxed text-[#8a2f16]">
            <strong className="font-semibold">The backend isn&apos;t running.</strong> The page couldn&apos;t reach{" "}
            <code className="font-mono text-[13px]">{API_URL}</code>. Start it with{" "}
            <code className="font-mono text-[13px]">cd backend &amp;&amp; uvicorn main:app --reload</code>, then refresh.
          </div>
        )}

        <div className="grid gap-5 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
          {/* Stage */}
          <div className="flex flex-col gap-3">
            <div
              className="relative aspect-[4/4.2] overflow-hidden rounded-[28px] transition-colors duration-500 sm:aspect-[16/12] lg:aspect-auto lg:min-h-[560px] lg:flex-1"
              style={{ backgroundColor: backdrop.color }}
            >
              <AvatarStage
                animation={animation}
                playing={playing}
                playId={playId}
                avatar={avatar}
                onAvatarStatus={setAvatarStatus}
                onFrame={setFrame}
                onEnded={() => !audioMode && setPlaying(false)}
              />
              {avatarStatus.loading && !busy && (
                <p className="absolute left-4 top-4 rounded-full bg-paper/85 px-3 py-1 text-xs text-ink-soft" aria-live="polite">
                  Loading avatar…
                </p>
              )}
              {busy && (
                <div className="absolute inset-0 grid place-items-center bg-paper/40 backdrop-blur-[2px]" aria-live="polite">
                  <p className="flex items-center gap-3 rounded-full bg-paper px-5 py-2.5 text-sm text-ink shadow-sm">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-accent" />
                    {busy}…
                  </p>
                </div>
              )}
              <p className="pointer-events-none absolute bottom-4 left-5 hidden text-[12px] sm:block text-ink-faint mix-blend-multiply">
                Drag to turn · scroll to zoom
              </p>
              <div className="absolute right-4 top-4 flex gap-1.5 rounded-full bg-paper/80 p-1.5 backdrop-blur" role="radiogroup" aria-label="Backdrop">
                {BACKDROPS.map((b) => (
                  <button
                    key={b.name}
                    type="button"
                    role="radio"
                    aria-checked={backdrop.name === b.name}
                    aria-label={`${b.name} backdrop`}
                    title={b.name}
                    onClick={() => setBackdrop(b)}
                    className={`h-5 w-5 rounded-full shadow-[inset_0_0_0_1px_rgb(0_0_0/0.12)] transition ${
                      backdrop.name === b.name ? "outline-2 outline-offset-2 outline-ink" : ""
                    }`}
                    style={{ backgroundColor: b.color }}
                  />
                ))}
              </div>
            </div>

            <div className="flex min-h-14 items-center gap-4 rounded-2xl bg-panel px-5 py-3">
              <NowSigning item={current} frame={frame} />
            </div>

            {audioMode && <audio ref={audioRef} src={result.audioUrl} controls className="w-full" aria-label="Uploaded audio" />}
            <div className="flex flex-wrap items-center gap-2">
              {!audioMode && (
                <>
                  <button type="button" onClick={() => setPlaying((p) => !p)} disabled={!animation} className="pill-small">
                    {playing ? "Pause" : "Play"}
                  </button>
                  <button type="button" onClick={() => animation && play(animation)} disabled={!animation} className="pill-small">
                    Replay
                  </button>
                </>
              )}
              <AvatarPicker
                avatar={avatar}
                onChange={(next) => {
                  setAvatar((prev) => {
                    if (prev.kind === "custom" && (next.kind !== "custom" || next.url !== prev.url)) URL.revokeObjectURL(prev.url);
                    return next;
                  });
                }}
                fileRef={avatarFileRef}
              />
            </div>
            {avatarStatus.error && (
              <p role="alert" className="text-sm text-[#8a2f16]">
                {avatarStatus.error}
              </p>
            )}
          </div>

          {/* Controls */}
          <div className="flex flex-col gap-6 rounded-[28px] bg-panel p-5 sm:p-7">
            <div role="tablist" aria-label="Input" className="grid grid-cols-3 gap-1 rounded-full bg-panel-deep p-1">
              {(
                [
                  ["text", "Type"],
                  ["audio", "Upload"],
                  ["mic", "Record"],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  role="tab"
                  aria-selected={mode === id}
                  onClick={() => setMode(id)}
                  className={`rounded-full px-3 py-2 text-[15px] transition ${
                    mode === id ? "bg-paper font-medium text-ink shadow-sm" : "text-ink-soft hover:text-ink"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {mode === "text" && (
              <div className="flex flex-col gap-3">
                <label htmlFor="lyrics" className="text-[15px] font-medium">
                  Lyrics or speech
                  <span className="ml-2 font-normal text-ink-faint">one phrase per line</span>
                </label>
                <textarea
                  id="lyrics"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  rows={6}
                  maxLength={4000}
                  className="resize-y rounded-2xl bg-paper p-4 text-[16px] leading-7 text-ink shadow-[inset_0_0_0_1px_var(--line)] outline-none focus:shadow-[inset_0_0_0_1.5px_var(--ink)]"
                />
                <button type="button" onClick={translate} disabled={!!busy || !text.trim() || offline} className="pill-accent self-start">
                  Sign it
                </button>
              </div>
            )}

            {mode === "audio" && (
              <div className="flex flex-col gap-4">
                <p className="text-[15px] leading-relaxed text-ink-soft">
                  A whole song or a talk works: mp3, wav, m4a or a video, up to 50 MB. Whisper writes out the words and
                  she signs each line as the audio reaches it. A full song takes a minute or two. Please only use audio
                  you have the rights to.
                </p>
                <input
                  ref={fileRef}
                  type="file"
                  accept="audio/*,video/*"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) transcribe(file, file.name);
                    e.target.value = "";
                  }}
                />
                <button type="button" onClick={() => fileRef.current?.click()} disabled={!!busy || offline} className="pill-accent self-start">
                  Choose a file
                </button>
              </div>
            )}

            {mode === "mic" && (
              <div className="flex flex-col gap-4">
                <p className="text-[15px] leading-relaxed text-ink-soft">
                  Sing or say a few lines, then stop. The recording is written out and signed in time with playback.
                </p>
                {recording ? (
                  <button type="button" onClick={stopRecording} className="pill self-start bg-ink text-white hover:bg-black">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-accent" />
                    Stop · {recordSeconds}s
                  </button>
                ) : (
                  <button type="button" onClick={startRecording} disabled={!!busy || offline} className="pill-accent self-start">
                    Start recording
                  </button>
                )}
              </div>
            )}

            <div className="flex items-center gap-4">
              <label htmlFor="speed" className="text-[15px] text-ink-soft">
                Speed
              </label>
              <input
                id="speed"
                type="range"
                min={0.5}
                max={2}
                step={0.25}
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                className="flex-1"
              />
              <span className="w-10 text-right font-mono text-sm">{speed}×</span>
            </div>

            {error && (
              <p role="alert" className="rounded-2xl bg-[#fdeee8] px-4 py-3 text-[15px] text-[#8a2f16]">
                {error}
              </p>
            )}

            <div className="flex min-h-0 flex-1 flex-col gap-3 border-t border-line pt-5">
              <div className="flex items-baseline justify-between gap-3">
                <h2 className="text-[15px] font-medium">ASL gloss</h2>
                <Legend />
              </div>
              {track.lines.length ? (
                <GlossTrack lines={track.lines} activeLine={track.activeLine} frame={frame} />
              ) : (
                <p className="text-[15px] leading-relaxed text-ink-faint">
                  Each line appears here in ASL word order, with the sign she is making highlighted.
                </p>
              )}
            </div>
          </div>
        </div>

        <Specs info={info} offline={offline} />
      </section>
    </div>
  );
}

function Specs({ info, offline }: { info: ApiInfo | null; offline: boolean }) {
  if (!info || offline) return null;
  const signCount = info.signs.recorded.length + info.signs.authored.length;
  const rows: [string, string][] = [
    ["Speech", `Whisper ${info.speech_model}`],
    ["Grammar", info.gloss_engine === "transformer" ? "Transformer" : "Rule-based"],
    ["Vocabulary", `${signCount} signs + A–Z fingerspelling`],
  ];
  return (
    <dl className="mt-6 flex flex-wrap justify-center gap-x-8 gap-y-2 text-[13px]" aria-label="Running now">
      {rows.map(([k, v]) => (
        <div key={k} className="flex gap-2">
          <dt className="text-ink-faint">{k}</dt>
          <dd className="text-ink-soft">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function AvatarPicker({
  avatar,
  onChange,
  fileRef,
}: {
  avatar: AvatarChoice;
  onChange: (a: AvatarChoice) => void;
  fileRef: React.RefObject<HTMLInputElement | null>;
}) {
  const options: { id: AvatarChoice["kind"]; label: string }[] = [
    { id: "realistic", label: "Aria" },
    { id: "mannequin", label: "Mannequin" },
  ];
  const chip = (on: boolean) =>
    `max-w-40 truncate rounded-full px-3.5 py-1.5 text-sm transition ${on ? "bg-paper font-medium text-ink shadow-sm" : "text-ink-soft hover:text-ink"}`;
  return (
    <div className="ml-auto flex items-center gap-0.5 rounded-full bg-panel p-1" role="group" aria-label="Performer">
      {options.map((o) => (
        <button key={o.id} type="button" aria-pressed={avatar.kind === o.id} onClick={() => onChange({ kind: o.id } as AvatarChoice)} className={chip(avatar.kind === o.id)}>
          {o.label}
        </button>
      ))}
      <button
        type="button"
        aria-pressed={avatar.kind === "custom"}
        onClick={() => fileRef.current?.click()}
        className={chip(avatar.kind === "custom")}
        title="A rigged .glb with MakeHuman, Mixamo or Ready Player Me bone names. Only use a real person's likeness with their permission."
      >
        {avatar.kind === "custom" ? avatar.name : "Your own .glb"}
      </button>
      <input
        ref={fileRef}
        type="file"
        accept=".glb,model/gltf-binary"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onChange({ kind: "custom", url: URL.createObjectURL(file), name: file.name });
          e.target.value = "";
        }}
      />
    </div>
  );
}

function Legend() {
  return (
    <div className="flex items-center gap-3 text-[13px] text-ink-faint">
      <span className="flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full bg-ink" /> sign
      </span>
      <span className="flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full shadow-[inset_0_0_0_1.5px_var(--ink-faint)]" /> spelled
      </span>
    </div>
  );
}
