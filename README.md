<h1 align="center">🤟 Silent Stage</h1>

<p align="center">
  <b>Turns live lyrics and speech into American Sign Language, performed by a realistic 3D signing avatar.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenAI_Whisper-412991?logo=openai&logoColor=white" />
  <img src="https://img.shields.io/badge/MediaPipe-0097A7?logo=google&logoColor=white" />
  <img src="https://img.shields.io/badge/Next.js_16-000000?logo=nextdotjs&logoColor=white" />
  <img src="https://img.shields.io/badge/Three.js-000000?logo=threedotjs&logoColor=white" />
  <img src="https://img.shields.io/badge/Tailwind_CSS-06B6D4?logo=tailwindcss&logoColor=white" />
</p>

<p align="center">
  Built by <b>Team EchoSignal</b> during the NUS program, 2026.
</p>

<p align="center">
  <img src="images/demo.gif" alt="Silent Stage signing 'Hello! I love you. Thank you, music!'" width="90%" />
</p>

---

## 📌 Why

Live concerts depend on sound, so Deaf and hard-of-hearing fans are often left out. Today the only option is a human interpreter. Fans have to book one weeks ahead, it costs the venue hundreds of dollars per show, and the fan ends up watching the interpreter instead of the artist.

**Silent Stage** is an end-to-end prototype that listens to a song or speech, translates it into **ASL gloss** and has a **3D avatar sign it in time with the audio**, with no advance booking.

<p align="center">
  <img src="images/concert-gap.png" alt="Traditional interpreter vs. AI avatar" width="85%" />
</p>

## ✨ Features

- 🎤 **Three inputs:** type lyrics, upload an audio or video file, or record from the microphone
- 🗣️ **Speech recognition** with OpenAI Whisper, with timestamps for every line
- 🔤 **English → ASL gloss** with a seq2seq **Transformer** (PyTorch), plus a transparent rule-based fallback that applies ASL grammar conventions (time words first, WH-questions last, no articles or "to be")
- 🧍 **Realistic 3D avatar** ("Aria", an original character): skinned 163-bone human with articulated fingers, strand-card hair, eyelashes, a high-resolution face texture (hair-by-hair eyebrows, lips, skin tone variation) and pore-level skin detail, built from CC0 MakeHuman assets and driven by a custom retargeting engine
- 😮 **ASL facial grammar:** brows down for WH-questions, brows up for yes/no questions, a head shake for negation and a nod for "yes". The avatar also mouths the words, blinks, breathes, and keeps eye contact with the audience, glancing at the hand while fingerspelling
- 🎭 **Bring your own performer:** load any rigged `.glb` with MakeHuman, Mixamo or Ready Player Me bone names, such as an avatar of an artist made with their consent. There's also a stylised mannequin for debugging pose data
- 🎵 **Whole songs:** upload a full track and the avatar signs every line in time, with the gloss list following along
- ✋ **Full A–Z fingerspelling**, including the motion letters J and Z, for any word without a known sign
- 🎥 **Record new signs from video:** a MediaPipe pipeline turns any ASL video clip into a sign the avatar can play
- ⏱️ **Audio sync:** each line is signed when it's sung, and sped up automatically to fit short lines
- 🔦 **Live gloss track** that highlights the sign or letter being performed

<p align="center">
  <img src="images/app-screenshot.png" alt="Silent Stage web app" width="95%" />
</p>

---

## 🏗️ Architecture

<p align="center">
  <img src="images/workflow.png" alt="Silent Stage pipeline" width="95%" />
</p>

```mermaid
flowchart LR
    A[🎤 Audio / mic / lyrics] --> B[Whisper<br/>speech → text + timestamps]
    B --> C[Transformer or rules<br/>English → ASL gloss]
    C --> D[Sign lexicon<br/>recorded · authored · fingerspelling]
    D --> E[Animator<br/>blending + arm IK]
    E --> F[Three.js avatar<br/>synced to audio]
    V[🎥 ASL video] --> M[MediaPipe Pose + Hands] --> D
```

| Stage | What it does | Code |
|---|---|---|
| **1. Speech recognition** | Audio → text, with a time range for every line | [`speech.py`](backend/silent_stage/speech.py) |
| **2. Text → ASL gloss** | Seq2seq Transformer with a rule-based fallback | [`nmt/`](backend/silent_stage/nmt), [`gloss.py`](backend/silent_stage/gloss.py) |
| **3. Sign lookup** | Recorded sign → hand-authored sign → fingerspelling | [`lexicon.py`](backend/silent_stage/lexicon.py) |
| **4. Animation** | Joins clips with smooth transitions and solves elbows with two-bone IK | [`animator.py`](backend/silent_stage/animator.py), [`clips.py`](backend/silent_stage/clips.py) |
| **5. Hand model** | Forward-kinematics hand producing all 26 ASL handshapes | [`handshapes.py`](backend/silent_stage/handshapes.py) |
| **6. Sign capture** | ASL video → MediaPipe 3D landmarks → avatar clip | [`extract.py`](backend/silent_stage/extract.py) |
| **7. Retargeting** | Aims each bone along its landmark segment, matches palm orientation, uses arm IK with torso clearance | [`gltfRig.ts`](frontend/components/avatar/gltfRig.ts) |
| **8. Face & performance** | Facial grammar per sign (from the backend's `face` markers), mouthing visemes, blinks, gaze, breathing | [`face.ts`](frontend/components/avatar/face.ts) |
| **9. Avatar build** | MakeHuman mesh, targets, skeleton and expression units → procedural textures, hair cards, morph targets → `.glb` | [`tools/avatar`](tools/avatar) |
| **10. Stage & UI** | Three.js renderer on a choice of backdrops, audio sync, gloss track, project page | [`frontend/components`](frontend/components) |

All stages share one skeleton format ([`skeleton.py`](backend/silent_stage/skeleton.py)): 9 upper-body points plus 21 landmarks per hand, normalised to shoulder width. As a result, signs captured from real video and signs generated in code play through the same avatar.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 🧰 Tech stack

| Layer | Technologies |
|---|---|
| **ML / AI** | OpenAI Whisper, PyTorch (Transformer encoder-decoder), MediaPipe Tasks (Pose + Hand Landmarker), OpenCV, NumPy |
| **Backend** | Python, FastAPI, Uvicorn, Pydantic |
| **Frontend** | Next.js 16 (App Router), React 19, TypeScript, Three.js (skinned glTF, inverse kinematics), Tailwind CSS 4 |
| **3D assets** | MakeHuman (CC0) base mesh, targets, skeleton and expression units, assembled into glTF (morph targets, PBR textures, sheen and clearcoat) with a NumPy + Pillow build script |
| **Quality** | Pytest (44 tests), ESLint, TypeScript strict mode, GitHub Actions CI |

---

## 🚀 Getting started

### Prerequisites
- Python 3.10+
- Node.js 20+
- [FFmpeg](https://ffmpeg.org/download.html) (Whisper uses it to read audio)

### 1. Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt   # or requirements.txt for text-only mode
uvicorn main:app --reload
```
The API runs at http://localhost:8000. Interactive docs are at http://localhost:8000/docs.
The first audio request downloads the Whisper `base.en` model (~140 MB). Sung vocals are harder than speech, so for songs use a larger model:
```bash
SILENT_STAGE_WHISPER_MODEL=small.en uvicorn main:app --reload
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:3000, then type some lyrics, upload a song or record yourself.

### 3. (Optional) Train the gloss Transformer
```bash
cd backend
# Quick check on the 40-sentence sample (a few seconds on a CPU)
python -m silent_stage.nmt.train --data data/parallel/sample.tsv --epochs 60
# Full training on ASLG-PC12 (~87k English/gloss pairs; a GPU is recommended)
python -m silent_stage.nmt.train --aslg-pc12 --epochs 15
```
This saves the model to `backend/models/gloss_transformer.pt`. The API switches from the rules to the Transformer automatically on its next start.

### 4. (Optional) Teach the avatar new signs from video
```bash
cd backend
python -m silent_stage.extract path/to/music.mp4 --gloss MUSIC --start 0.5 --end 2.0
```
This writes `data/signs/MUSIC.json`. From then on the avatar plays the recorded sign instead of fingerspelling the word.

### 5. (Optional) Rebuild or customise the avatar
The avatar ships prebuilt in `frontend/public/avatars/aria.glb`. To change her look (body shape, skin, hair, outfit), edit the recipe and colours at the top of [`build_avatar.py`](tools/avatar/build_avatar.py), then run:
```bash
python tools/avatar/build_avatar.py
```
To use a different character, pick **Avatar → Load your own (.glb)** in the app. Only use avatars of real people with their permission.

### Run the tests
```bash
cd backend && pytest
```
```bash
cd frontend && npm run lint && npm run typecheck
```

---

## 🔌 API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/api/info` | Active engines and the signs the avatar knows |
| `POST` | `/api/gloss` | `{text}` → ASL gloss, line by line |
| `POST` | `/api/animate` | `{gloss: [...]}` → animation frames and timeline |
| `POST` | `/api/translate` | `{text, speed}` → gloss and animation in one call |
| `POST` | `/api/transcribe` | audio file → Whisper segments, each with gloss and animation |

---

## 📁 Project structure

```
Silent_Stage/
├── backend/
│   ├── main.py                  # FastAPI app
│   ├── silent_stage/
│   │   ├── speech.py            # Whisper speech recognition
│   │   ├── gloss.py             # English → gloss (rules + model loader)
│   │   ├── nmt/                 # Transformer: model, data, training, inference
│   │   ├── skeleton.py          # shared skeleton format + arm IK
│   │   ├── handshapes.py        # hand kinematics + ASL handshapes
│   │   ├── clips.py             # fingerspelling + hand-authored signs
│   │   ├── lexicon.py           # sign lookup
│   │   ├── animator.py          # gloss → continuous animation
│   │   └── extract.py           # MediaPipe: video → recorded sign
│   ├── data/parallel/sample.tsv # sample English/gloss pairs
│   ├── data/signs/              # recorded signs (JSON)
│   └── tests/                   # pytest suite
├── frontend/
│   ├── app/                     # Next.js App Router
│   ├── components/              # AvatarStage (Three.js), Studio, Site, GlossTrack…
│   │   └── avatar/              # glTF retargeting rig, face animator, mannequin
│   ├── public/avatars/aria.glb  # the realistic avatar
│   └── lib/                     # API client + types
├── tools/avatar/               # builds aria.glb from CC0 MakeHuman assets
│   ├── build_avatar.py          # body, face texture, expressions, glTF writer
│   ├── hair.py                  # strand-card ponytail
│   └── textures.py              # procedural skin, knit, hair and lash textures
├── docs/ARCHITECTURE.md
└── .github/workflows/ci.yml
```

---

## 🧗 Challenges & what we learned

- **Data is scarce and heavy.** ASL video datasets are small, costly to annotate and slow to decode (`.mp4`/`.mp3`). We switched to MediaPipe landmarks, a few KB per sign instead of megabytes of video, and designed one skeleton format for every stage.
- **ASL is its own language, not word-for-word English.** It has different word order, no articles and time markers at the start. That's why a seq2seq Transformer with attention fits the gloss step, with transparent rules as a fallback when no model is trained.
- **Off-the-shelf models needed adapting.** Pretrained pose models assume a mirrored selfie view, and signers turn sideways. We assign hands to arms by position and use MediaPipe's metric 3D world landmarks, so proportions survive head and body turns.
- **Timing matters in music.** Signs are scheduled per Whisper segment and sped up within limits, so the avatar keeps pace with the song.
- **A face is half of ASL.** Questions, negation and affirmation are marked with the eyebrows and head, not only the hands. The glosser now tags each sign with its facial grammar, and the avatar performs it through 11 expression morph targets.
- **Realistic bodies collide with themselves.** The stylised avatar's signs went straight through a realistic chest. Retargeting now scales each reach to the avatar's arm length, keeps hands in front of a depth profile of the body, and solves elbows with two-bone IK.

## ⚠️ Current limitations

- The 7 word signs and 26 handshapes are hand-authored approximations. Recording signs from fluent signers with `extract.py` is the way to make the avatar accurate.
- Facial grammar covers questions, negation and affirmation. Topic marking, adverbial mouth morphemes (such as MM and CHA) and emotion are not modelled yet. Mouthing is approximated from the spelling of each word.
- The rule-based glosser is a fallback. For real translation quality, train the Transformer on ASLG-PC12 or a larger corpus.
- This is a research prototype. It does not replace a qualified human interpreter.
- Only upload audio you have the rights to use, and only load avatars of real people with their consent.

## 🔭 Roadmap

- [x] Realistic avatar, plus loading your own rigged performer avatar
- [ ] Photo-real performer video via motion transfer (First Order Motion Model), with the artist's consent
- [ ] Streaming, real-time transcription during live shows
- [x] ASL facial grammar for questions, negation and affirmation; mouthing, blinking and gaze
- [ ] Emotion transfer from the singer's voice, and mouth morphemes
- [ ] More sign languages: BSL, ISL
- [ ] Cinema "digital sign track", video conferencing and EdTech integrations

---

## 👥 Team EchoSignal

| Name | University |
|---|---|
| Dhruvishi Amin | MIT, Bengaluru |
| Shrey Bansal | Manipal University, Jaipur |
| Hirak Nikhil Parekh | VIT, Vellore |
| Deshna Dey | SRMIST, KTR |
| Kishaunjith S | VIT, Chennai |

## 🙏 Acknowledgements

- [OpenAI Whisper](https://github.com/openai/whisper)
- [Google MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [MakeHuman](https://github.com/makehumancommunity/makehuman): base mesh, targets, skeleton, weights and eye textures (CC0), used to build the avatar
- [ASLG-PC12](https://huggingface.co/datasets/achrafothman/aslg_pc12): English–ASL gloss parallel corpus (Othman & Jemni, 2012)
- [First Order Motion Model](https://github.com/AliaksandrSiarohin/first-order-model) (Siarohin et al., NeurIPS 2019), which inspired the roadmap
- [Three.js](https://threejs.org/)
