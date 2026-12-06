const REPO = "https://github.com/dhruvishi/Silent_Stage";

/** The wordmark: two hands' worth of arcs around a stage light. */
function Mark() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden className="shrink-0">
      <circle cx="11" cy="11" r="3.2" fill="var(--accent)" />
      <path d="M4.2 7.2a8 8 0 0 0 0 7.6M17.8 7.2a8 8 0 0 1 0 7.6" stroke="var(--ink)" strokeWidth="1.8" fill="none" strokeLinecap="round" />
    </svg>
  );
}

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-paper/90 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-6 px-5 sm:px-8">
        <a href="#top" className="flex items-center gap-2 text-[19px] font-semibold tracking-[-0.03em]">
          <Mark />
          silent stage
        </a>
        <nav aria-label="Main" className="flex items-center gap-1 text-[15px]">
          <a href="#studio" className="hidden rounded-full px-3 py-2 text-ink-soft hover:text-ink sm:block">
            Studio
          </a>
          <a href="#how" className="hidden rounded-full px-3 py-2 text-ink-soft hover:text-ink sm:block">
            How it works
          </a>
          <a href="#faq" className="hidden rounded-full px-3 py-2 text-ink-soft hover:text-ink sm:block">
            FAQ
          </a>
          <a href={REPO} className="pill-soft ml-2 !px-4 !py-2" target="_blank" rel="noreferrer">
            Source code
          </a>
        </nav>
      </div>
    </header>
  );
}

const STEPS = [
  {
    title: "Listen",
    body: "Whisper turns a song or a voice into lines of text, each with a start and end time.",
  },
  {
    title: "Reorder into ASL",
    body: "ASL has its own grammar. Each line becomes a gloss: time first, question words last, no “the” or “is”.",
  },
  {
    title: "Find each sign",
    body: "Signs recorded from video come first, then hand-animated ones. Anything else is fingerspelled, letter by letter.",
  },
  {
    title: "Shape the hands",
    body: "A small hand model bends every finger joint, and the arms reach with inverse kinematics so they never stretch.",
  },
  {
    title: "Add the face",
    body: "Brows rise for yes/no questions and drop for “what” and “where”. The head shakes for “not”, and the mouth follows the word.",
  },
  {
    title: "Keep time",
    body: "Each line starts with the music. Lines too long for their slot are signed faster, up to two and a half times.",
  },
];

export function About() {
  return (
    <section id="how" className="mx-auto max-w-3xl px-5 pb-8 pt-24 sm:px-8">
      <h2 className="section-title">How it works</h2>
      <p className="prose-body mt-4">
        Silent Stage turns lyrics and speech into American Sign Language for Deaf and hard-of-hearing audiences. It
        is a chain of small steps you can inspect, rather than one black box, so you can see where each sign came
        from.
      </p>
      <ol className="mt-12 grid gap-x-12 gap-y-10 sm:grid-cols-2">
        {STEPS.map((s, i) => (
          <li key={s.title}>
            <p className="font-mono text-[13px] text-ink-faint">{String(i + 1).padStart(2, "0")}</p>
            <h3 className="mt-1.5 text-[21px] font-medium tracking-[-0.02em]">{s.title}</h3>
            <p className="mt-2 text-[15px] leading-relaxed text-ink-soft">{s.body}</p>
          </li>
        ))}
      </ol>

      <div className="mt-16 rounded-3xl bg-panel p-6 text-[15px] leading-relaxed text-ink-soft sm:p-7">
        <p>
          <strong className="font-semibold text-ink">Where it falls short.</strong> The vocabulary is small, so many words
          are fingerspelled where a signer would use a sign. Facial grammar covers questions, negation and “yes”, but
          not topic marking, mouth morphemes or the emotion in a performance. Mouthing is guessed from spelling. Song
          lyrics are often poetic, and a rule-based gloss can miss what a line really means.
        </p>
        <p className="mt-3">
          It is a student research prototype and does not replace a qualified human interpreter. Feedback from Deaf
          signers is the most useful thing it could get.
        </p>
      </div>
    </section>
  );
}

const FAQ = [
  {
    q: "Can it replace a human interpreter?",
    a: "No. Interpreters convey meaning, rhythm and feeling, and they adapt to the room. Silent Stage is a prototype for exploring what an always-available signer could do, not a substitute for one.",
  },
  {
    q: "What can I put in?",
    a: "Typed lyrics or speech, an audio or video file (a whole song is fine, up to 50 MB), or a recording from your microphone. Use audio you have the rights to.",
  },
  {
    q: "Where does my audio go?",
    a: "To the Silent Stage backend you run yourself. Whisper runs on that machine, and nothing is sent to a third-party service.",
  },
  {
    q: "Why are some words spelled out?",
    a: "When a word has no recorded or authored sign yet, the avatar fingerspells it. New signs can be captured from a short video with the included MediaPipe tool, and the avatar uses them straight away.",
  },
  {
    q: "Can I use a different avatar?",
    a: "Yes. Load any rigged .glb with MakeHuman, Mixamo or Ready Player Me bone names. Avatars with ARKit face shapes also get the facial grammar. Only use a likeness of a real person with their permission.",
  },
];

export function Faq() {
  return (
    <section id="faq" className="mx-auto max-w-3xl px-5 pb-24 pt-16 sm:px-8">
      <h2 className="section-title">Questions</h2>
      <div className="mt-8 border-t border-line">
        {FAQ.map((item) => (
          <details key={item.q} className="group border-b border-line">
            <summary className="flex cursor-pointer list-none items-center justify-between gap-6 py-5 text-[18px] font-medium tracking-[-0.01em] [&::-webkit-details-marker]:hidden">
              {item.q}
              <span aria-hidden className="relative h-3.5 w-3.5 shrink-0">
                <span className="absolute left-0 top-1/2 h-[1.5px] w-full -translate-y-1/2 bg-ink" />
                <span className="absolute left-1/2 top-0 h-full w-[1.5px] -translate-x-1/2 bg-ink transition-transform group-open:scale-y-0" />
              </span>
            </summary>
            <p className="prose-body -mt-1 pb-6 pr-10">{item.a}</p>
          </details>
        ))}
      </div>
    </section>
  );
}

export function SiteFooter() {
  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-6xl flex-col gap-3 px-5 py-8 text-sm text-ink-faint sm:flex-row sm:items-center sm:justify-between sm:px-8">
        <p className="flex items-center gap-2">
          <Mark /> Silent Stage · Team EchoSignal
        </p>
        <p>
          A research prototype ·{" "}
          <a href={REPO} className="underline decoration-line underline-offset-4 hover:text-ink" target="_blank" rel="noreferrer">
            Source on GitHub
          </a>
        </p>
      </div>
    </footer>
  );
}
