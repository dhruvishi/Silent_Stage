# Silent Stage: architecture

This document explains how a line of lyrics becomes a signing avatar, and the
design decisions behind each stage.

## 1. One skeleton format for everything

Every stage produces or consumes the same frame format
([`skeleton.py`](../backend/silent_stage/skeleton.py)):

```json
{
  "pose":  [[x, y, z] × 9],   // nose, shoulders, elbows, wrists, hips
  "left":  [[x, y, z] × 21],  // MediaPipe hand landmarks
  "right": [[x, y, z] × 21]
}
```

* **Origin** is the midpoint of the shoulders and **1 unit = shoulder width**,
  so clips from different people and cameras line up.
* **Axes:** +x is the viewer's right (the signer's left), +y is up and +z
  points towards the viewer. These are Three.js's own axes, so the frontend
  needs no conversion.

Clips recorded from real video and clips generated in code are therefore
interchangeable, and the animator can blend between them.

## 2. Speech → text (Whisper)

[`speech.py`](../backend/silent_stage/speech.py) loads Whisper once and
transcribes the uploaded file. Whisper's **segments** (a line of text with a
start and end time) drive the audio sync: the frontend starts each segment's
animation when the audio reaches `segment.start`.

If a segment's natural signing time is longer than the segment, the API
re-renders it faster, up to 2.5× (see `_fit_segment` in
[`main.py`](../backend/main.py)).

## 3. Text → ASL gloss

ASL is not signed English. The word order is different, articles and "to be"
are dropped, time markers come first and WH-question words usually come last.

* **Transformer** ([`nmt/`](../backend/silent_stage/nmt)): an encoder-decoder
  with 3 + 3 layers and d_model 256 (~4M parameters in the Transformer
  layers, plus embeddings that grow with the vocabulary). It uses word-level vocabularies, label smoothing, AdamW and greedy
  decoding, and training reports corpus BLEU-4. It's loaded automatically when
  `models/gloss_transformer.pt` exists.
* **Rules** ([`gloss.py`](../backend/silent_stage/gloss.py)): a deterministic
  fallback, so the system works without a trained model. It expands
  contractions, drops function words, moves time words to the front and
  WH-words to the end, reduces words to their base form (`dancing → DANCE`),
  merges multi-word signs (`thank you → THANK-YOU`) and maps pronouns.

**Facial grammar.** `non_manual()` in `gloss.py` tags each sign with the
non-manual marker it should carry: `whq` (brows down) for WH-questions, `ynq`
(brows up, head forward) for yes/no questions, `neg` (head shake) for signs
under negation and `aff` (nod) for YES. The tags travel in each timeline item's
`face` field.

## 4. Gloss → signs (lexicon)

[`lexicon.py`](../backend/silent_stage/lexicon.py) resolves each token in this order:

1. **Recorded** – `data/signs/<GLOSS>.json`, captured from video (§6)
2. **Authored** – keyframed signs in [`clips.py`](../backend/silent_stage/clips.py)
   (HELLO, ME, YOU, LOVE, THANK-YOU, YES, NO)
3. **Fingerspelled** – letter by letter, with J and Z traced in the air and
   double letters slid sideways

## 5. Hand model and animation

[`handshapes.py`](../backend/silent_stage/handshapes.py) is a small
forward-kinematics hand. Each finger has MCP/PIP/DIP flexion plus spread, and
the thumb is driven by a target point. The target can be another finger's
tip, which gives the closed shapes of O and F. All 26 letters plus a few
extra shapes (1, 5, FLAT) are defined in about 40 lines.

[`clips.py`](../backend/silent_stage/clips.py) interpolates **parameters**
(finger angles, wrist position, palm orientation) between keyframes, so a
hand morphs naturally from one letter to the next. Elbows come from two-bone
inverse kinematics (`solve_elbow`), so the arms keep a constant length.

[`animator.py`](../backend/silent_stage/animator.py) concatenates the clips.
Between tokens it blends whole frames. Hands blend relative to their wrists,
so they keep their shape, and elbows are re-solved mid-transition. The
timeline it returns (token, kind, start and end frame, and per-letter frames
for fingerspelling) drives the highlighted gloss in the UI.

## 6. Capturing signs from video (MediaPipe)

[`extract.py`](../backend/silent_stage/extract.py) runs MediaPipe's **Pose
Landmarker** and **Hand Landmarker** (Tasks API, video mode) on every frame:

* It uses MediaPipe's **metric 3D world landmarks**, not 2D image coordinates,
  so a signer who turns sideways keeps correct proportions.
* Hands are assigned to the nearest pose wrist. MediaPipe's handedness label
  assumes a mirrored selfie image, so it isn't used.
* Short gaps in detection are interpolated, and a 3-frame moving average
  removes jitter.
* Each hand is re-attached to its smoothed wrist, and hips or nose that are
  off-screen fall back to the rest pose.

## 7. The realistic avatar

[`tools/avatar/build_avatar.py`](../tools/avatar/build_avatar.py) assembles an
original character from CC0 MakeHuman data and writes one skinned glTF file:

* **Body:** the base mesh shaped with macro targets (gender, age, a mixed
  ethnicity blend, proportions).
* **Skeleton:** MakeHuman's 163-bone default rig. Joint positions come from
  its joint vertex groups, and every bone stores its tail in `extras.tail`, so
  the frontend knows each bone's rest direction, including fingertips.
* **Outfit:** the skin-tight helper layer, relaxed into a sweater with Laplacian
  smoothing that may fill hollows but never sinks below the body. Skin under the
  outfit is removed so it can't poke through.
* **Face texture:** the head gets its own spherical UV map. A depth-tested
  rasterizer bakes each texel's 3D position and normal (outer surfaces win, so
  lips and ears don't overlap), and the skin is painted per texel in 3D: tone
  variation, cheeks, lips with a cupid's bow, hair-by-hair eyebrows, a soft
  hairline with baby hairs, plus a roughness map (oilier T-zone, matte cheeks).
  A tiling pore normal map adds fine detail.
* **Expressions:** 11 morph targets (blink, squint, eyes wide, brows up / inner
  up / down, mouth open, smile, pucker, wide, press) mixed from MakeHuman's CC0
  expression units and stored as sparse glTF morph targets.
* **Hair:** a scalp shell with an alpha-faded hairline, plus about 1,000
  strand cards ([`hair.py`](../tools/avatar/hair.py)) grown from the scalp,
  routed above the ears and gathered into a ponytail. Cards use an alpha-cut
  strand texture ([`textures.py`](../tools/avatar/textures.py)).
* **Eyes and mouth:** fitted high-poly eyes with a recoloured iris, eyelash
  strips that follow the blink morph, teeth, tongue and a dark mouth cavity.

## 8. Retargeting ([`gltfRig.ts`](../frontend/components/avatar/gltfRig.ts))

Landmarks can't be copied onto a body with different proportions, so:

1. **Arms:** the data's shoulder→wrist reach is scaled to the avatar's arm
   length. The target wrist is pushed in front of a precomputed depth profile
   of the torso and face (hand clearance), and the elbow is solved with
   two-bone IK, bent the way the data's elbow points.
2. **Palm:** the hand bone is rotated so its knuckle frame (wrist, index,
   middle, pinky) matches the landmarks, which sets the palm direction.
3. **Fingers:** each phalanx is aimed along its landmark segment.
4. **Torso and head:** they follow the shoulder line and nose direction (head damped).

Bones are found by name (MakeHuman, Mixamo, Ready Player Me), with punctuation
ignored. Models are normalised to face +z and scaled to shoulder width, so
any compatible `.glb` can be dropped in.

## 9. Face and performance ([`face.ts`](../frontend/components/avatar/face.ts))

Each frame the stage tells the rig what is being signed (`Performance`: the
current word, whether it is fingerspelled, how far through it is, and the
facial marker). `FaceAnimator` turns that into expression weights and head motion:

* **Facial grammar:** markers fade in and out over about 0.15 s and set the
  brows, eyes and head (nod, shake, question lean).
* **Mouthing:** approximate visemes from the word's letters, held then blended.
* **Life:** randomised blinks (sometimes double), small eye saccades, a glance
  at the hand when fingerspelling starts, breathing and a slight weight shift.
* **Gaze:** the eye bones aim at the camera, so the avatar keeps eye contact.

Avatars with ARKit blendshapes (for example Ready Player Me) are driven through
a name mapping, so a user-loaded `.glb` gets the same face.

## 10. Whole songs

A 4-minute song gives about 50 Whisper segments. Each one is animated
separately and, when needed, sped up to fit its time slot. Rendered signs are
cached per (token, speed), because songs repeat words. Responses are gzipped:
about 7 MB of frames shrink to about 0.4 MB. The UI swaps animations at segment
boundaries and auto-scrolls the gloss list.

## 11. Frontend

* [`AvatarStage.tsx`](../frontend/components/AvatarStage.tsx) is a plain
  Three.js scene with no extra 3D framework. It hosts one `Rig` at a time:
  the realistic glTF avatar (§8), a user-loaded `.glb`, or the
  [`Mannequin`](../frontend/components/avatar/mannequin.ts), which draws
  limbs as cylinders between joints with 21-joint hands and is useful for
  debugging pose data. If a model fails to load, the stage falls back to the
  mannequin. Frames are linearly interpolated for smooth playback at any
  refresh rate. The key light casts soft (PCF) shadows onto the stage floor.
* Like a human interpreter, the avatar wears plain dark clothing so its hands
  stand out.
* The renderer is transparent and the floor only catches the shadow, so the
  stage takes whichever backdrop colour the viewer picks (sand, sky, blush,
  sage or night).
* The page itself ([`Site.tsx`](../frontend/components/Site.tsx)) is kept
  light and quiet: white space, warm grey panels and one accent colour, so the
  avatar is the only thing that moves.
* [`Studio.tsx`](../frontend/components/Studio.tsx) handles the three inputs
  (lyrics, file, microphone via `MediaRecorder`) and syncs the avatar to
  `<audio>` playback.
