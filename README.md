<h1 align="center">Silent Stage</h1>

<p align="center">
  <b>Turns live lyrics and speech into American Sign Language, performed by a realistic 3D signing avatar.</b>
</p>

<p align="center">
  <img src="images/demo.gif" alt="Silent Stage signing 'Hello! I love you. Thank you, music!'" width="90%" />
</p>

<p align="center">
  <img src="images/app-screenshot.png" alt="Silent Stage web app" width="95%" />
</p>

---

## Why

Live concerts depend on sound, so Deaf and hard-of-hearing fans are often left out. Today, the only option is a human interpreter. Fans have to book one weeks ahead, it costs the venue hundreds of dollars per show, and the fan ends up watching the interpreter instead of the artist.

**Silent Stage** is an end-to-end prototype that listens to a song or speech, translates it into **ASL gloss** and has a **3D avatar sign it in time with the audio**, with no advance booking.

---

## Architecture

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

## Tech stack

| Layer | Technologies |
|---|---|
| **ML / AI** | OpenAI Whisper, PyTorch (Transformer encoder-decoder), MediaPipe Tasks (Pose + Hand Landmarker), OpenCV, NumPy |
| **Backend** | Python, FastAPI, Uvicorn, Pydantic |
| **Frontend** | Next.js 16 (App Router), React 19, TypeScript, Three.js (skinned glTF, inverse kinematics), Tailwind CSS 4 |
| **3D assets** | MakeHuman (CC0) base mesh, targets, skeleton and expression units, assembled into glTF (morph targets, PBR textures, sheen and clearcoat) with a NumPy + Pillow build script |
| **Quality** | Pytest (44 tests), ESLint, TypeScript strict mode, GitHub Actions CI |

---

## Challenges & what we learned

- **Data is scarce and heavy.** ASL video datasets are small, costly to annotate and slow to decode (`.mp4`/`.mp3`). We switched to MediaPipe landmarks, a few KB per sign instead of megabytes of video, and designed one skeleton format for every stage.
- **ASL is its own language, not word-for-word English.** It has different word order, no articles and time markers at the start. That's why a seq2seq Transformer with attention fits the gloss step, with transparent rules as a fallback when no model is trained.
- **Off-the-shelf models needed adapting.** Pretrained pose models assume a mirrored selfie view, and signers turn sideways. We assign hands to arms by position and use MediaPipe's metric 3D world landmarks, so proportions survive head and body turns.
- **Timing matters in music.** Signs are scheduled per Whisper segment and sped up within limits, so the avatar keeps pace with the song.
- **A face is half of ASL.** Questions, negation and affirmation are marked with the eyebrows and head, not only the hands. The glosser now tags each sign with its facial grammar, and the avatar performs it through 11 expression morph targets.
- **Realistic bodies collide with themselves.** The stylised avatar's signs went straight through a realistic chest. Retargeting now scales each reach to the avatar's arm length, keeps hands in front of a depth profile of the body, and solves elbows with two-bone IK.
  
___

## Current limitations

- The 7 word signs and 26 handshapes are hand-authored approximations. Recording signs from fluent signers with `extract.py` is the way to make the avatar accurate.
- Facial grammar covers questions, negation and affirmation. Topic marking, adverbial mouth morphemes (such as MM and CHA) and emotion are not modelled yet. Mouthing is approximated from the spelling of each word.
- The rule-based glosser is a fallback. For real translation quality, train the Transformer on ASLG-PC12 or a larger corpus.
- This is a research prototype. It does not replace a qualified human interpreter.
- Only upload audio you have the rights to use, and only load avatars of real people with their consent.


---

## Acknowledgements

- [OpenAI Whisper](https://github.com/openai/whisper)
- [Google MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [MakeHuman](https://github.com/makehumancommunity/makehuman): base mesh, targets, skeleton, weights and eye textures (CC0), used to build the avatar
- [ASLG-PC12](https://huggingface.co/datasets/achrafothman/aslg_pc12): English–ASL gloss parallel corpus (Othman & Jemni, 2012)
- [First Order Motion Model](https://github.com/AliaksandrSiarohin/first-order-model) (Siarohin et al., NeurIPS 2019), which inspired the roadmap
- [Three.js](https://threejs.org/)
