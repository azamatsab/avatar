# Engineering notes — Flux consistent character pipeline

This document complements `README.md` with the **trade-offs, failed
experiments, and lessons**. It is written as interview material: to show how a
pipeline was debugged, not just how it was assembled.

## Contents
1. [Dataset decisions](#dataset-decisions)
2. [Training choices and checkpoint selection](#training-choices-and-checkpoint-selection)
3. [The PuLID iteration story — three versions, one lesson](#the-pulid-iteration-story--three-versions-one-lesson)
4. [ControlNet — why selective application matters](#controlnet--why-selective-application-matters)
5. [ComfyUI v0.19 / PuLID-Flux compatibility patch](#comfyui-v019--pulid-flux-compatibility-patch)
6. [Goodhart's law: ArcFace ≠ visual quality](#goodharts-law-arcface--visual-quality)
7. [What I'd do differently](#what-id-do-differently)

---

## Dataset decisions

### 1. WhatsApp-compressed inputs were the first blocker

The initial 23-photo set was Telegram-forwarded (`photo_*.jpg`), with long-edge
1280 px and visible JPEG artifacts. Nine of them were below 1024 px on the
short side and unusable for LoRA at 1024-px resolution. I asked for originals
→ received 21 WhatsApp-exports at 3024–4160 px. Still compressed, but with
enough information for LoRA to learn.

**Lesson:** never train identity on messaging-app images if the original
camera files exist. The quality degradation in training data directly causes
"plastic skin" in PuLID output because the face encoder is learning the JPEG
artifact distribution, not just the face.

### 2. Auto-filter with face-area threshold

`scripts/analyze.py` detects faces with insightface `buffalo_l`, builds an
identity centroid from the single-face images, then rejects:

- images where no face was detected
- images whose largest face is too far from the centroid (`reject_not_subject`)
- images where the subject face is < 0.6 % of the image area (`reject_face_too_small`)

The area threshold was lowered from 1.5 % → 0.6 % after it rejected a valid
full-body shot. This is a recurring tension: **face-too-small is a true
problem for identity training, but full-body shots are exactly what we need
for body composition learning**. Accepted compromise: keep the photo, let
ai-toolkit's bucketing assign it to the 704 × 1408 bucket where the face is
still ~150 px after resize.

### 3. Face-aware cropping around multi-person photos

Three photos had the subject physically overlapping another person (hug
pose). Geometric crop couldn't separate them. My first `crop.py` had a bug:
the "grow until other face is included" logic didn't handle the case where
the initial *subject + padding* crop already contained part of another face.

Two fixes applied:

- **`fix_crop.py`**: rewrote the logic to *start from full image and shrink*,
  taking the largest-area cut that still excludes every non-subject face.
- **Targeted blur**: for three photos where even shrinking couldn't fully
  separate (faces were adjacent), I applied a strong Gaussian blur on the
  non-subject face bbox. InsightFace stopped detecting it; Flux learned to
  ignore the blurred patch. Two out of three photos went back to clean
  single-face.

The third photo (06, pier with two men side-by-side) was unfixable cleanly
and dropped entirely. **Better to lose one photo than poison the training
set with a partial second identity.**

### 4. Caption format

Flux face LoRAs work best with a trigger word and minimal scene description,
**not** full VLM captions describing the subject's features. Reason: if
captions describe the subject ("brown hair, broad face"), the LoRA learns to
attach those attributes *to the text tokens* rather than to the trigger
token. The trigger becomes weaker because the textual attributes do the
work.

Used three categories based on face-area fraction:

- `> 8 %`  → `"a close-up photo of ohwx man"`
- `2-8 %`  → `"a portrait photo of ohwx man"`
- `< 2 %`  → `"a photo of ohwx man, full body"`

Did not use Florence-2 / BLIP2 — simpler is better here.

---

## Training choices and checkpoint selection

### Bf16 without quantization

The `ai-toolkit` 24 GB example uses `quantize: true` (8-bit). I initially
inherited this setting, but on the 48 GB A6000 it wastes headroom and costs
speed (dequantize on every forward pass). Switching to full bf16 gave:

- **+37 % faster sampling** during validation (20.9 s/img → we measured from
  33.5 s/img quantized on the same 1024 × 1024 sample)
- Same VRAM budget was sufficient: peak 42 GB of 48 GB available
- Trained batch size 2 with `gradient_checkpointing: true`

### Step-count miscalculation (honest mistake)

When I switched from `bs=1, grad_accum=2` (effective batch 2) to `bs=2,
grad_accum=1` (also effective batch 2), I kept `steps: 2500` without thinking.
That meant training saw each image twice as often compared to the quantized
path, and total runtime went from expected 3 h to 4.6 h. I noticed mid-run and
chose to let it continue — more image-views rarely hurt LoRA quality at rank
32.

### Checkpoint selection: why step 1750

I saved every 250 steps (10 checkpoints) and ran visual inspection across
1000–2500. Findings:

- **1000**: identity ethnicity locked in, but facial structure still
  generic
- **1250**: features tightening, stubble appearing on all generations (a
  bias toward an older face)
- **1500–1750**: peak — identity recognizable, prompt adherence intact,
  style flexibility preserved
- **2000–2500**: marginal changes; risk of overfitting on the training
  backgrounds (e.g. always outputting the Fila shirt when prompted
  "casual clothing")

**Chose step 1750** as the best compromise: sharper than 1500, not yet
overfit. The convergence curve was unusually flat between 1000 and 2500 —
which I take as evidence that 20 photos × rank-32 LoRA saturates early on
Flux. With more photos or rank 48, the curve would probably extend longer.

---

## The PuLID iteration story — three versions, one lesson

The full-stack compare initially showed **LoRA-only producing better visual
results than LoRA+PuLID**, even though ArcFace metric said the opposite. I
tried three versions before the gap closed.

### v1 — default (weight 0.9, full-time scheduling)

| Param | Value |
|---|---|
| reference image | `dataset/processed/09.jpg` (Fila t-shirt close-up) |
| `weight` | **0.9** |
| `start_at` / `end_at` | `0.0` / `1.0` |
| ArcFace mean | 0.80 (std 0.012) |
| Visual | Faces became round and generic. "Plastic skin" complaint. |

Clear sign that PuLID was **overpowering** LoRA: its face cross-attention
injection ran for every step, drowning the LoRA's weight delta.

### v2 — reduced weight (0.75)

| Param | Value |
|---|---|
| `weight` | 0.75 |
| `start_at` / `end_at` | `0.0` / `1.0` |
| Visual | Same issue, slightly reduced intensity. |

Reducing weight wasn't enough — the problem was *temporal coverage*, not
just magnitude.

### v3 — low weight + temporal scheduling (final)

| Param | Value |
|---|---|
| reference image | `dataset/processed/15.jpg` (sharp frontal, neutral expression) |
| `weight` | **0.4** |
| `start_at` | **0.15** (let Flux + LoRA build composition first 15 %) |
| `end_at` | **0.9** (release on the last 10 % so skin detail finishes naturally) |
| ArcFace mean | 0.783 (std 0.095) |
| Visual | **Natural skin, LoRA-sharp, identity preserved** |

Three insights combined:

1. **Reference quality matters more than parameters.** 09.jpg was a
   compressed 1024-px crop; 15.jpg was the sharpest close-up in the set.
   PuLID's ArcFace+EVA-CLIP encoder propagates input noise into the face
   output.

2. **Weight alone is a blunt knob.** 0.4 works here, but 0.4 everywhere
   would still dominate if you apply it all 25 steps.

3. **Temporal scheduling is the real fix.** PuLID works best as a
   "middle-and-late nudge": let LoRA + base Flux lay down composition and
   pose on early steps, apply PuLID on middle steps (where the identity
   is being fleshed out), then release at end so skin textures finish
   naturally. `start_at=0.15, end_at=0.9` is the sweet spot found
   empirically.

ArcFace mean actually went **down** from v1 (0.80) to v3 (0.78), but median
went *up* (0.81 → 0.84) and the max is higher (0.86 vs 0.81). **Perceptual
quality went up substantially.** This is the Goodhart's-law payoff
described below.

---

## ControlNet — why selective application matters

### First attempt: one pose, all prompts, 1024 × 1024

I extracted a pose skeleton from `20.jpg` (full-body standing) and wired it
into the workflow for all 9 prompts. Results: **face cropped on almost every
image**, composition broken for close-up prompts (the pose tried to fit a
full body in a square canvas, pushing the head against the top edge).

Two separate bugs combined:

1. **Aspect mismatch**: the pose skeleton was 512 × 704 (portrait), the
   generation canvas was 1024 × 1024 (square). ControlNet stretched /
   center-cropped the skeleton, and the head landed at the very top of the
   canvas with no room for hair/scalp.
2. **Wrong concept**: close-up prompts *shouldn't* use a full-body pose. The
   pose is irrelevant semantic information for a headshot — and irrelevant
   control nets introduce distortion because the model still tries to obey
   them.

### Fix

- **Conditional application**: ControlNet is applied *only* to the three
  explicitly full-body prompts (`forest_hike`, `mountain_winter`,
  `desert_sunset`). For everything else, the "full" config copies the same
  image from the `03_lora_pulid` gallery.
- **Aspect-matched generation**: full-body prompts run at `896 × 1216`
  (portrait, 3:4), matching the pose skeleton aspect.
- **Padded skeleton**: regenerated pose_ref with 18 % top padding, 7 %
  bottom, centered horizontally, so the head is at roughly ¼ height, not
  at the very top.
- **Strength + scheduling**: `strength=0.4`, `end_percent=0.35`. Barely
  touches later steps, only nudges the pose during composition-forming
  first third.

### Strength sweep: soft vs hard pose control

I ran two CN configurations on the same 3 full-body prompts and same pose
skeleton, measured both by ArcFace sim and by visual pose adherence.

| Configuration | Mean ArcFace | Visual pose obedience |
|---|---|---|
| weak CN: `strength=0.4, end_percent=0.35` | 0.768 | ~0 — arm stayed where prompt wanted (walking, in pockets) |
| strong CN: `strength=0.85, end_percent=0.80` | **0.710** | **high** — arm raised on all 3 images, matching skeleton |

The `-0.07` identity drop from weak→strong CN is the real senior-level
trade-off. At `strength=0.4` CN is effectively decorative; at `strength=0.85`
it actually overrides the semantic prompt (`"hiking"` was forced to produce
a standing arm-raised figure, not a walker).

**Rule of thumb**: if your pose skeleton matches the prompt's implicit pose
(e.g. `mountain_winter` → static standing), weak CN is enough. If the
skeleton is *deliberately* different from the prompt (arm-raised during
hiking), you need strong CN to override the prompt prior, and you will pay
the identity cost.

In a production pipeline, the right pattern is:
1. Tag prompts by *implicit pose* at authoring time.
2. Pick matching skeleton from a pose bank.
3. Run with `strength=0.4-0.5` if matched, `strength=0.8+` if unmatched.
4. Always verify with both ArcFace (metric) and human review (quality).

**Interview one-liner:** *"We apply ControlNet per-composition, not
globally. Close-ups have no skeleton, headshots have no skeleton, full-body
shots get the pose skeleton. That's how production character pipelines are
built."*

---

## ComfyUI v0.19 / PuLID-Flux compatibility patch

The `balazik/ComfyUI-PuLID-Flux` node monkey-patches `Flux.forward_orig` to
inject id_embeds. ComfyUI v0.19 (current at project time) added a new
`timestep_zero_index` kwarg to `forward_orig`, which breaks the monkey-patch:

```
TypeError: forward_orig() got an unexpected keyword argument 'timestep_zero_index'
```

**Fix**: added `**kwargs` to the signature of the patched `forward_orig` in
`custom_nodes/ComfyUI-PuLID-Flux/pulidflux.py:65`. One-line change, takes
the extra kwargs silently. Upstream issue not yet filed — on the to-do
list.

This kind of monkey-patching conflict with upstream ComfyUI is one reason
I'd prefer `cubiq/PuLID_ComfyUI` style integration (native nodes instead of
runtime patching) in a production deployment.

---

## Goodhart's law: ArcFace ≠ visual quality

The v1 PuLID configuration gave the highest ArcFace similarity (0.80 mean,
0.012 std — all generations clustered in a 0.78–0.81 band) while visually
producing the *worst* faces. This isn't a bug, it's a structural issue:

- PuLID was trained with an ArcFace-consistency loss as part of its
  objective. It has strong gradient signal to push generations toward the
  reference's ArcFace embedding.
- Its training loss also includes a contrastive and diversity term, but
  the contrastive term is measured in the ArcFace space too.
- So what PuLID optimizes is: *"find a face whose ArcFace embedding is as
  close as possible to the reference's, while being diverse enough from
  other PuLID outputs"*.
- A face that has the reference's ArcFace embedding **is not the same as
  a face that looks like the reference**. They're different optimization
  targets that happen to correlate most of the time.

When PuLID's weight is high, it exploits this gap: generations that are
*cosine-similar in ArcFace space* but *visually averaged*. The metric says
"great identity match!" while perception says "generic face".

**The fix is not a better metric, but a better workflow**: manual visual
review on every config change, and `weight<0.5` so the metric-gaming regime
is avoided. A production system should use both (a) automated ArcFace +
CLIP-I similarity as a cheap regression check, **and** (b) a small
hand-labeled review pass whenever the pipeline parameters change.

---

## What I'd do differently

1. **Source data**: insist on raw DSLR / phone camera originals from day
   one. Every compression round (Telegram → WhatsApp → JPEG recompression)
   costs ~3 % of max attainable sharpness and ends up in the LoRA weights.
2. **Dataset size**: 20 photos is a floor, not a target. 40–50 would allow
   rank 48 LoRA with more capacity for fine features.
3. **Multi-pose ControlNet bank**: curate 6–8 pose skeletons (headshot,
   medium, full-body standing, sitting, walking, profile) and attach one
   per prompt-type. Let the prompt dictate which pose to apply.
4. **Native PuLID integration**: re-implement PuLID-Flux as a diffusers
   pipeline rather than rely on the monkey-patched ComfyUI node. Lose the
   GUI, gain stability.
5. **Full inference benchmark**: systematically sweep PuLID weight
   (`0.3, 0.4, 0.5, 0.6`) × start_at (`0.0, 0.1, 0.15, 0.2`) × end_at
   (`0.8, 0.9, 1.0`) = 36 configs, rank by combined ArcFace + CLIP-I +
   hand-rated perceptual score. Do this once per new subject.
6. **Data review before training**: I should have looked at every cropped
   image before starting ai-toolkit. The 3 hug-pose failures were only
   caught mid-run when I inspected the bucket distribution.
7. **Train at rank 48 from the start**: the flat loss curve past step 1000
   suggests LoRA saturation. Larger rank is the right next experiment.

---

## Final parameter table (reproducibility)

```yaml
# LoRA
linear: 32
optimizer: adamw8bit
lr: 1e-4
batch_size: 2
gradient_accumulation_steps: 1
steps: 2500            # chose checkpoint 1750
dtype: bf16
quantize: false
ema_decay: 0.99
resolution: [768, 1024]

# PuLID v3 (final)
reference: dataset/processed/15.jpg
weight: 0.4
start_at: 0.15
end_at: 0.9

# Union ControlNet Pro (pose only, full-body prompts only)
# Final config demonstrates strong pose override (arm raised)
strength: 0.85            # strong, forces pose against prompt prior
start_percent: 0.0
end_percent: 0.8          # release only at tail
cn_type: openpose
resolution: 896x1216
pose_source: dataset/processed/20.jpg (OpenPose), keypoints programmatically
             modified — person's left arm raised (elbow at head level,
             wrist above head), padded 18% top, 7% bottom

# Inference
steps: 25
guidance: 3.5
sampler: euler
scheduler: simple
seed: 42 (walking per prompt)
```
