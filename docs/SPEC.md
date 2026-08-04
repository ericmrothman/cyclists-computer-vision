# Cyclist Computer Vision — Rebuild Spec

**Status:** Living design document. Update this file as decisions are made,
phases land, or scope changes — this should always reflect the current plan,
not just the plan as of the day it was written.

**Audience:** Anyone (including future-you, including an AI assistant)
picking up work on this repo. Each numbered section is meant to be readable
on its own — you shouldn't need the rest of the doc memorized to pick up
Phase 5, for example.

---

## 0. Problem Statement

### 0.1 What this software is actually for

This is an **evidence-gathering tool for a data-journalism project** about
cyclist/rider behavior on NYC streets. It processes batches of fixed(ish)
street-camera footage and produces three specific findings, each of which
may end up cited in a published story:

1. **Wrong-way riding rate** — how many riders travel against traffic flow.
2. **Phone-use rate** — how many riders are visibly using a phone while riding.
3. **Bike-type mix** — the breakdown of what riders are actually riding
   (electric Citi Bike, regular Citi Bike, other e-bike, other road bike,
   scooter).

### 0.2 What "correct" means here

Because the output may be quoted in print, **every number must be
defensible**, not just "the model said so." That is the single biggest
thing that distinguishes this from a typical CV side project, and it drives
several concrete design requirements:

- Every flagged event (wrong-way, phone-use, uncertain bike-type) must have
  **inspectable evidence** attached (a short clip, not just a single frame)
  — so a human can independently verify or reject any claim.
- Any threshold-based "confirmation" should be validated against a
  **reviewed, labeled set of real events**, not tuned by eyeballing one or
  two clips and hoping it generalizes.
- The pipeline should produce a **precision number** ("of N flagged events,
  M were confirmed by human review") that can go in a methodology footnote,
  not just a raw count.

### 0.3 Deployment context

- Runs **locally on Apple Silicon (MPS)**. Multi-hour batch runs are
  acceptable. Cloud GPU is explicitly out of scope for now — don't add
  complexity to support it prematurely.
- **CSV is the storage format**, deliberately, everywhere — `events.csv`,
  `labels.csv`, etc. No SQLite/databases. This is a constraint, not an
  oversight: CSV is what the author knows how to work with downstream
  (spreadsheets, pandas, whatever the story-writing tooling ends up being),
  and simplicity here is valued over schema rigor.

- Primary use case is a **batch of existing/upcoming footage from one or a
  few camera angles** for the current story. A secondary, lower-priority
  goal is being able to **point this at a new camera setup later** with
  config changes (see Camera Profiles, §2.6) rather than a rewrite — it does
  NOT need to generalize perfectly out of the box.

---

## 2. Target Architecture

### 2.1 High-level pipeline shape

```
video file
  -> frame loop
      -> rider detection + tracking (single model.track() call, §2.2)
      -> class-merge/dedup pass (§2.2)
      -> coasting (bridge short gaps, kept from current design)
      -> per-track displacement history update
      -> phone-use classification AT THE CROSSING via trained classifier
         (§2.4 — judged from the live frame buffer ~1s after each
         crossing, not from the encoded clip)
      -> [end of video / periodically]
         -> wrong-way classification via N-tripline check (§2.3)

         -> bike-type classification via trained classifier (§2.5)
      -> event + evidence-clip generation for EVERY tripline-claimed
         crossing, not just flagged ones (§2.7, 2026-07-25 redesign)
  -> events.csv written incrementally (crash-resilient, same pattern as today)
  -> [separate, human-run step] review tool reads/corrects/writes that
     same events.csv directly — no second review_queue.csv (§2.7)
  -> [separate, offline step] training pipelines consume reviewed data (§2.4, §2.5)
```


Crash-resilience (segmented video writer, incremental CSV writes, checkpoint
resume) is a genuinely good part of the current design — **kept as-is**,
just wired into the new modules.

### 2.2 Unified rider detection & tracking

**Target design:**

- **One `model.track()` call per frame**, with the candidate class list
  widened to whatever's needed to catch all 5 bike-type categories
  end-to-end (bicycle, motorcycle, plus whatever COCO class(es) scooters
  tend to score as — needs empirical check against real footage; if COCO
  has no usable scooter-adjacent class, this is itself an argument for
  fine-tuning, see §2.2.1) **and** person (class 0), all in the same
  tracked call.
- **Explicit post-hoc class-merge pass**, run immediately after detection,
  before anything else touches the boxes: for any two boxes of different
  "bike-candidate" classes whose IoU exceeds a merge threshold, treat them
  as one physical object — keep the higher-confidence box, drop the other,
  *before* the tracker ever assigns them independent track IDs. This
  replaces `agnostic_nms` (which pools NMS suppression across the whole
  frame including persons — the actual root cause of bug #2 in §1.2) with
  a deliberate, bike-candidate-only merge step. Person boxes are never
  included in this merge pool, so bug #2 cannot recur structurally, not
  just by convention.
- **Keep coasting** (constant-velocity extrapolation to bridge short
  detection gaps) for now — still useful even after the merge fix, since
  brief occlusion/motion blur can still cause a real gap unrelated to
  class ambiguity.
- **Rider matching** (which person box belongs to which bike) stays IoU-based
  against the bike box, per the existing, already-correct
  `RIDER_MATCH_MIN_IOU` reasoning (IoA was gameable by contained boxes; IoU
  isn't — no change needed here, just carry it forward).

#### 2.2.1 Path to a fine-tuned detector (future, not blocking)

The real fix for the class-ambiguity problem is a detector that's actually
seen these bikes. This needs labeled data, which this rebuild produces as a
side effect: every crop saved for bike-type classification (§2.5) is also a
candidate detector fine-tuning example. Once enough are labeled:

- Fine-tune with a single unified `rider_vehicle` detection class (don't
  reproduce the bicycle-vs-motorcycle distinction at the detector level at
  all — that distinction is handled by the bike-type *classifier*, §2.5,
  applied after detection).
- This is explicitly a **later phase**, gated on having enough labeled
  crops from real usage of the pipeline below. Don't block Phase 2 (this
  section) on it.

### 2.3 Wrong-way detection

**Target design: N triplines per camera profile, each with an independent
rule type.**

A camera profile (§2.6) defines a **list of tripwires**, each with a
`rule` field selecting one of three behaviors:

1. **`counting_only`** — no direction semantics at all. Fires once per
   track_id on its first crossing (either direction); the only thing
   consulted downstream is "has this track_id already been counted toward
   total riders." This is the sole mechanism for the total-riders
   denominator — fully decoupled from every wrong-way determination below.
2. **`bidirectional`** — requires an actual side-crossing (today's
   `sv.LineZone` transition-based trigger, kept as-is) to fire at all;
   which direction it crossed determines `correct` vs. `wrong`. Used for
   the main flow-of-traffic line.
3. **`unconditional_wrong_side`** — being observed on a configured "trap"
   side of this line AT ALL unconditionally flags wrong-way, whether by an
   observed crossing OR by a track's very first-ever frame already
   sitting on that side (this generalizes today's line-2 "first-seen-in-
   trap-zone" gap-fix, §1.2 #5, into an explicit, first-class rule rather
   than a bolted-on special case). This is what covers the bottom-right
   corner: it needs no sustained tracking, no displacement history, and no
   requirement that the rider ever reach the main counting line — a single
   frame with the box on the trap side is sufficient, so an ID reassignment
   mid-corner doesn't defeat it (the new ID's first frame is just as much
   "on the trap side" as the old one's was).

**Any number of lines, any mix of rule types**, per profile — not
hardcoded to exactly one of each. **A track_id is only ever counted/
determined ONCE, by whichever line's condition it satisfies FIRST,
chronologically** — this is a direct generalization of the current code's
existing behavior (today's shared `crossed_tripwire_ids` set already
guarantees a bike_id is only ever counted once, by whichever of the two
hardcoded lines catches it first; this just extends that same guarantee to
however many lines a profile defines). Concretely, every frame: for every
track_id NOT yet claimed by any line, check every line's condition in the
profile's list order; the first line (in that per-frame check, and across
frames — a track_id claimed on an earlier frame is simply skipped on all
later frames) whose condition fires **claims** that track_id permanently —
it's now (a) counted toward total riders, and (b) assigned that line's
resulting direction (`correct`/`wrong` for `bidirectional`, always `wrong`
for `unconditional_wrong_side`, blank/no-direction for `counting_only`).
Every other line ignores an already-claimed track_id from then on.

This resolves the corner-turn case cleanly without needing any decoupled
"counting" vs. "flagging" bookkeeping: a rider whose first-ever qualifying
event is the corner trap line's first-seen-on-trap-side check gets claimed
by THAT line, on THAT frame — before they've had any chance to reach the
main line at all — and that single claim is simultaneously their count
AND their `wrong` direction. There's only one total-riders denominator
(every track_id ever claimed by any line), unambiguous by construction —
no separate open question about what the denominator should include.

**Auto-suggesting line placement/direction**: for a `bidirectional` line,
the median crossing-direction across all tracks that cross it in a clip is
a reasonable first-pass "correct" direction suggestion (same rationale as
the earlier vector-based draft). For `unconditional_wrong_side` lines,
there's no meaningful "median" to suggest — the trap side has to be placed
deliberately by a human looking at where wrong-way riders actually enter
frame. Either way: suggestions are logged/printed for human confirmation,
never silently auto-applied.


### 2.4 Phone-use detection

**Target design:** phone use is judged by a **trained image classifier**
over rider crops from a short window around the crossing moment, not by
hand-measured pose geometry or a generic object detector's "phone" class.

**The semantic rule first (2026-07-31): `phone_flag` means *using a
phone at the moment of crossing*.** A rider who stops to use their phone
before or after passing the line is doing something acceptable — a
different behavior from riding through the count line phone-in-hand —
and must not be flagged. This is a policy statement, not a tuning
choice, and it's enforced structurally: frames outside the crossing
window are never shown to the classifier, at inference or in training
(§2.4.1). The first design judged the whole 6-second evidence clip,
which made a rider stopping to phone 2.5s after crossing
indistinguishable from an at-the-line phone user.

- **When it runs — at the crossing, from the live buffer**
  (`vision/phone_judgment.py`'s `PhoneCrossingJudge`). Every
  tripline-claimed crossing (no direction filter — a wrong-way rider on
  a phone is still a phone user) is queued at its crossing frame and
  judged once `PHONE_JUDGE_WINDOW_AFTER_SEC` (~1s) of footage has
  elapsed. The first design instead ran at clip-finalize time, ~3s plus
  encode time after the crossing — past most riders' on-screen life, so
  the output video's PHONE chip and HUD counter were structurally always
  late. Judging at crossing+1s lands while the rider is typically still
  tracked: the chip lights the same frame the judgment is made, and
  judgment works even in `--no-save-clips` runs, because the model never
  needed the encoded file — only the crops.
- **Input**: up to `PHONE_INFERENCE_FRAMES` rider crops spread evenly
  across `[crossing - PHONE_JUDGE_WINDOW_BEFORE_SEC, crossing +
  PHONE_JUDGE_WINDOW_AFTER_SEC]`, gathered from the shared downscaled
  frame buffer and cropped/resized by the **exact** geometry chain the
  evidence clips use (`vision/rider_crops.py` — one implementation, two
  consumers, so inference crops cannot drift from the clip frames the
  training data is built from). ±1.0s was chosen against the first
  labelled dataset: 32 of its 34 positive crossings' reviewer marks fall
  inside ±1.0s of the crossing — reviewers already treat phone use as an
  at-the-line observation. A single frame is often ambiguous (motion
  blur, occlusion, a hand near the face that isn't holding anything);
  several frames across the window usually aren't.
- **Model**: a small image classifier (fine-tuned from a lightweight
  pretrained backbone, mirroring the bike-type classifier's approach,
  §2.5.5; wrapper: `vision/phone_classifier.py`) predicts a phone-use
  probability per sampled frame; the K-th-highest per-frame probability
  (`PHONE_AGGREGATE_TOP_K`) is the per-crossing probability.
- **Decision threshold**: the per-crossing probability is compared
  against a precision-oriented threshold (favor precision over recall —
  a missed phone-use crossing still gets caught and corrected at human
  review like any other row, §2.7.4; a wrongly-flagged one erodes trust
  in every flagged number) to produce the prefilled `phone_flag` guess
  written to `events.csv`. The threshold is read off the PER-CROSSING
  sweep (`training/sweep_phone_threshold.py`, §5.3) — never off
  metrics.json's per-frame sweep, which measures a different
  distribution (§2.4.1) — and stays provisional until measured on
  reviewed footage the serving model wasn't trained on.
- **Training data**: every reviewer-confirmed `phone_flag` label in
  `events.csv` (`review_status=="reviewed"`, §2.7.6) is a training
  example — no separate labeling step, same pattern as bike-type
  (§2.5.3). Training frames come from the evidence clips, confined to
  the same crossing window (§2.4.1).
- **Versioning & retraining**: same loop as bike-type (§2.5.7) — each new
  labeling batch triggers dataset rebuild → retrain → evaluate against
  the previous version's held-out performance → promote only if it
  doesn't regress (§6.2).
- **What it writes**: `phone_flag` (the prefill), `phone_flag_prob`,
  `phone_flag_source`, `phone_flag_pred` (§3, §6.1) — landed via
  `EventLogger.apply_phone_prediction`, usually through the dirty-row
  reconcile since the row is written a few frames after the crossing,
  before the window elapses. A judge that couldn't judge (no usable
  crops, unloadable model) reports `None` and the row keeps its blank
  provenance — a broken model must never manufacture confident-looking
  negatives.
- **The one train/inference asymmetry, on record**: training frames are
  decoded from H.264-encoded clips; live judgment crops never pass
  through an encode. Believed negligible at libx264 defaults, but it is
  a real distribution difference — before trusting a post-redesign
  sweep, sanity-check per-crossing probabilities clip-vs-memory on one
  run (§5.3).

**2.4.1 Training pipeline**

Mirrors bike-type's four-piece shape (§2.5.4-§2.5.7):

- **Dataset builder** (`vision/phone_dataset.py`,
  `training/build_phone_dataset.py`): reads reviewer-confirmed
  `phone_flag` rows from `events.csv`, samples frames from each row's
  evidence clip (`clip_path`), and writes a versioned, class-stratified
  train/val split (`data/training/phone_use/v{N}/{train,val}/
  {true,false}/*.jpg`). Positive (`True`) examples are rare relative to
  negatives, so the split/training weighting needs to actively account
  for that imbalance (class weighting or oversampling) rather than
  assume a natural balance the way bike-type's more even classes could.
  That imbalance is handled in **two halves**: the builder caps how far
  negative frames may outnumber positive ones
  (`PHONE_MAX_NEGATIVE_FRAME_RATIO`, subsampling whole negative
  *crossings* so the grouping below is never broken, and reporting what
  it dropped), and the training script rebalances what's left. The cap
  exists because an extreme raw ratio makes rebalancing unstable on its
  own, and makes val precision on the rare class swing on a handful of
  frames.
- **Nothing is written at review time.** Marking a phone moment stores a
  *number* in `phone_evidence_times`, never an image — frame extraction
  is deferred entirely to this builder (`materialize_dataset` is the only
  function in it that decodes video). Two things follow, both
  deliberate: a mis-mark is a CSV edit rather than an orphaned image
  file, and every sampling knob (window width, frames per mark, blur
  floor, negative ratio) can be re-tuned and the *whole* dataset rebuilt
  as a fresh `v{N}` from the same marks, with no re-reviewing. No
  cropping is applied to an extracted frame either: clips are already
  cropped to the rider's bike box (§2.7.1), so a clip frame *is* a rider
  crop. `crop_path`/`thumb_path` are the bike-type builder's inputs
  (§2.5.4), not this one's.
- **Frame selection — not naive uniform sampling.** Which frames get
  pulled from a clip matters a lot for a rare, momentary behavior like
  phone use: a clip may only show the phone clearly for a fraction of
  its length, and blindly sampling across the whole clip risks labeling
  frames where nothing's visible as positive examples — reintroducing
  the same kind of label noise this redesign is meant to fix. Frame
  selection is instead anchored to moments the reviewer explicitly points
  at, as part of the same pass in which they judge the row:
  - **Positives (`phone_flag=True`)**: the reviewer scrubs the evidence
    clip to the frame where the phone use is *clearest* and marks it —
    one deliberate click or keystroke in the review tool (§2.7.3) —
    which is stored in the `phone_evidence_times` column (§3). The dataset
    builder samples its training frames from a short window
    (`PHONE_EVIDENCE_WINDOW_SEC`) around each marked timestamp, not
    blindly across the whole clip. Marking is **active on purpose**: an
    earlier version of this design read whatever timestamp the
    (autoplaying, looping) clip happened to be showing at Confirm, which
    is an essentially arbitrary frame and therefore worthless as an
    anchor. The cost is one extra action per positive — and positives are
    the rare class, so it's paid rarely.
  - **Several marks per crossing are allowed** (up to
    `PHONE_EVIDENCE_MAX_MARKS`), and worth making when the phone use
    *looks* genuinely different at each — raised to the ear, down at the
    bars, re-raised at a new angle. That's pose diversity a classifier can
    learn from. Re-marking the same instant is not, so marks landing within
    one window of each other are collapsed to one (the windows would
    overlap anyway, yielding near-duplicate frames). The cap exists because
    frames from one crossing are one rider, one bike, one jacket, one
    lighting condition: past a handful, extra marks mostly let a single
    crossing dominate the already-rare positive class. The builder should
    likewise cap frames per crossing rather than let mark count alone
    decide how much one crossing contributes.
  - **Timestamps, not ranges.** Each anchor is a marked frame; the builder
    is what expands it into a window, so a reviewer-dragged time range
    would mostly duplicate that expansion while costing a drag interaction
    instead of a keystroke. If per-row window widths ever turn out to
    matter, that's a later additive column, not a change to this one.
  - **Split grouped by `event_id`** (not by frame) — see
    `PHONE_VAL_RATIO`'s comment. Every frame sampled from one crossing must
    land in train *or* val, never both. Frames from a single crossing are
    near-duplicates of each other, so splitting them across the two lets a
    model score well on validation by recognizing the *rider* rather than
    the behavior — which would make the val precision/recall that §6.2's
    promotion gate trusts into fiction. Multi-marking makes this more acute,
    but it's a requirement even with one mark per row.
  - **Marks are confined to the crossing window (2026-07-31).** §2.4's
    at-the-crossing rule applies to training too: the builder maps the
    crossing into clip time (`crossing_offset_in_clip` —
    `min(CLIP_SECONDS_BEFORE, crossed_time_sec)`, which resolves
    start-truncated clips exactly) and drops marks outside
    `PHONE_JUDGE_WINDOW_BEFORE/AFTER_SEC` around it, with half a sample
    window of slack for edge cases and mild clip-time compression. A
    positive whose EVERY mark is off-crossing is **excluded outright**,
    never converted to a negative — an old-policy True label is not a
    safe negative, so it contributes nothing. Both drops are reported
    first-class (`marks_outside_window`,
    `positive_all_marks_outside_window`); measured cost on the first
    labelled dataset: 2 of 34 positive crossings. The review tool draws
    the window on its clip timeline and warns (doesn't block) on an
    out-of-window mark (§2.7.3).
  - **Negatives (`phone_flag=False`)**: no marking needed. Any frame of
    a rider not using a phone is a valid negative — but the builder
    samples them from the crossing window, not the whole clip, so the
    rider distance/angle/size distribution the model trains on matches
    the one `PhoneCrossingJudge` will actually show it.
  - **Quality-gating backstop (both classes)**: within whichever window
    it's sampling from, the builder scores candidate frames by cheap
    proxies (blur via variance-of-Laplacian, rider-box size/occlusion)
    and drops the worst before writing — this can't fix "wrong moment
    entirely" but does filter obviously unusable frames a blind sampler
    would otherwise include.
- **Training script** (`training/train_phone_use.py` +
  `vision/phone_use_training.py`): fine-tunes a small classifier, writes
  `data/models/phone_classifier_v{N}/` (`weights.pt` + a `metrics.json`
  with precision/recall/F1/support/confusion matrix, computed the same
  way as bike-type's, §2.5.5).
  - **Rebalancing is oversampling, not loss weights** — a constraint of
    the tool, not a preference. Ultralytics' classification loss is a
    bare mean-reduction `F.cross_entropy` with no per-class `weight=`
    argument (verified against 8.4.102), so there is no class-weight
    kwarg for `train()` to pass through. The script instead **stages** a
    training tree (`data/models/phone_classifier_v{N}/dataset/`) of
    symlinks back into the dataset version, repeating minority-class
    links until the train split reaches
    `PHONE_TRAIN_TARGET_CLASS_RATIO`. Staging rather than editing
    `v{N}/` in place keeps the dataset version an immutable artifact
    (§2.5.7's "never overwritten" applies to datasets as well as
    models), and puts an exact record of what a model trained on inside
    that model's own directory. **`val/` is linked straight through,
    never oversampled** — duplicating validation frames would inflate
    the rare class's apparent support and corrupt the very numbers
    §6.2's gate reads.
  - **Metrics are reported at a threshold, and the threshold is
    recorded.** A binary classifier's precision/recall are meaningless
    without stating the operating point, and §2.4 wants a
    precision-oriented one rather than plain argmax. So `metrics.json`
    carries the `threshold` it was computed at plus a
    `threshold_sweep` (precision/recall/F1 at each of
    `PHONE_THRESHOLD_SWEEP`) — free, since every val probability is
    already in hand. §6.2's promotion gate must compare two versions at
    the *same* threshold; the recorded value is what makes that
    checkable. **But this per-frame table must never be used to pick
    `PHONE_DECISION_THRESHOLD`** — the deployed decision thresholds the
    per-CROSSING aggregate, a different distribution (eight samples give
    the marginal frame distribution eight chances per crossing to clear
    the bar). Measured divergence on v1: per-frame P=.558 at 0.7 vs
    per-crossing P=.317 on the same reviewed footage. The threshold is
    read off `training/sweep_phone_threshold.py`'s per-crossing table
    instead (§5.3).
- **Inference integration** (`vision/phone_judgment.py` +
  `vision/phone_classifier.py`): `PhoneClassifier.load_latest()` loads
  whichever trained version should serve (§6.2's promotion rule) — same
  "caller owns the expensive model, never raises, degrades to blank if
  nothing's trained yet" pattern as `BikeTypeClassifier` (§2.5.6).
  `PhoneCrossingJudge` owns *when and on what*: it gathers the crossing
  window's crops from the shared buffer (`vision/rider_crops.py`, the
  same geometry the clips are encoded from), calls `predict_frames`,
  aggregates, thresholds, and run_vision.py drains the judgment into
  `EventLogger.apply_phone_prediction` — see §2.4 for why this replaced
  the original clip-finalize-time design.
- **Retraining loop**: same versioning/promotion convention as §2.5.7 —
  old versions never overwritten, a new version promoted only if it
  doesn't regress any class's precision/recall on the same held-out
  split (§6.2).
- Runnable directly or via the batch-run launcher's **"Retrain phone
  model"** button (§2.8.3) — the same two-job (dataset-build → train)
  queue pattern as the existing bike-type retrain button.


### 2.5 Bike-type classification (new capability)


**Taxonomy** (fixed 5 classes, but keep the list config-driven so it's easy
to extend):

- `electric_citibike`
- `regular_citibike`
- `other_ebike`
- `other_road_bike`
- `scooter`

**2.5.1 Crop capture — upstream dependency**

Scooters (and possibly some e-bike variants) may not reliably score as
`BIKE_CLASSES=[1,3]` in COCO-pretrained YOLO at all today, meaning they may
never even generate a box to crop. This must be checked empirically against
real footage first. If COCO has no usable class for scooters, the unified
detection call (§2.2) needs its candidate class list widened accordingly
(or, worst case, a temporary lower-confidence/no-class-filter pass
specifically to confirm scooters are geometrically detectable at all before
deciding how to capture them). **This is a blocking dependency for
labeling scooters** — flag as open question if it turns out COCO can't
find scooters at any reasonable confidence.

**2.5.2 `labels.csv` schema**

One row per labeled crop. Lives alongside the crops it labels (e.g.
`data/output/labels.csv`, referencing crop paths under
`data/output/crops/`).

| column | meaning |
|---|---|
| `crop_path` | path to the labeled image (crop, not thumb) |
| `video_source` | which video this crop came from |
| `bike_id` | track ID at time of capture |
| `label` | one of the 5 taxonomy values, or `unsure`/`skip` |
| `labeled_by` | free-text (name/initials) — useful if more than one person ever labels |
| `labeled_at` | ISO timestamp |

**Superseded 2026-07-25** — see §2.5.3 below: there is no longer a
separate `labels.csv`/labeling tool. This schema is kept here as a
historical record of the original design; the per-crossing review tool
(§2.7.3) now plays this role directly via `events.csv`'s own
`bike_type`/`bike_type_source` columns (§3).


**2.5.3 Labeling tool — folded into the per-crossing review tool
(2026-07-25)**

There is no separate bike-type labeling script. Every tripline-claimed
crossing already gets reviewed by a human in the per-crossing review tool
(§2.7.3), and that same review pass already has the crop/clip on screen and
a `bike_type` dropdown right next to it — so the review tool's `bike_type`
correction IS the bike-type label for that crossing; `events.csv`'s own
`bike_type`/`bike_type_source` columns (§3) serve as `labels.csv` would
have. This removes an entire second tool + a second file (`labels.csv`) a
label could drift out of sync with, at the cost of one less flexible
labeling surface than a purpose-built one (e.g. no active-learning
prioritization by "detector class flip-flopped" or "classifier least
confident" — see below for what that costs).

**Active-learning prioritization** (once there's enough reviewed data to
make this meaningful, and once a v1 bike-type classifier exists to be
"least confident" about) is deferred, not designed away — if it turns out
to matter once real volume exists, it can be added as a *sort order* on the
review tool's row list (§2.7.3's `/api/rows`) rather than a separate tool:
prioritize rows whose track was observed flip-flopping between detector
classes during detection (cross-reference against `debug_detections.csv`
if `--debug-detections` was used), or (once a v1 classifier exists) rows
where it's least confident.


**2.5.4 Dataset builder**

**Updated 2026-07-26** — reads reviewed rows straight out of `events.csv`
(`review_status=="reviewed"`, `bike_type` column), NOT a separate
`labels.csv` — that file was retired by §2.5.3's 2026-07-25 redesign
along with the standalone labeling tool; this sentence in the original
draft was never updated to match at the time. Implemented as
`python/vision/dataset.py` (pure planning logic: which rows count, the
min-images guardrail, the stratified split — fully unit-tested,
`python/tests/test_dataset.py`) plus a thin CLI,
`python/training/build_bike_type_dataset.py`, which does the actual file
copying and versioned-directory creation. Produces a versioned train/val
split:


- Stratified by class (don't let a common class like `regular_citibike`
  dominate the split ratios in a way that starves rare classes like
  `scooter` in validation).
- Folder-per-class layout (standard for both a YOLO classification head and
  most simple image classifiers).
- Written to `data/training/bike_type/v{N}/{train,val}/{class_name}/*.jpg`
  — versioned so old splits aren't silently overwritten as more labels
  accumulate.
- **Minimum-images-per-class guardrail**: refuse (or loudly warn) to
  include a class in training if it has fewer than some minimum count
  (open question, §8, propose ~20-30 as a starting floor) — better to
  report "not enough data for scooter yet" than to ship a class with a
  meaningless confidence score.

**2.5.5 Training script**

**Implemented 2026-07-26** as `python/training/train_bike_type.py` (thin
CLI) + `python/vision/bike_type_training.py` (pure/injectable decision
logic — train kwargs, val-set walking, metrics computation — fully
unit-tested in `python/tests/test_bike_type_training.py` with zero
ultralytics/GPU dependency, same split as §2.5.4's dataset builder). Given
no `--dataset-dir`, defaults to the highest-numbered existing version
under `BIKE_TYPE_TRAINING_DIR` via a new `vision.dataset.latest_version_dir`
helper (the read-side counterpart to `next_version_dir`).

- Base model: **YOLO11's classification variant**
  (`config.BIKE_TYPE_CLASSIFIER_BASE_WEIGHTS`, defaulting to
  `models/yolo11n-cls.pt`) fine-tuned on the crops — reuses the same
  ultralytics dependency already in the project, runs fine locally on MPS,
  and is small/fast enough for multi-hour-acceptable local training. (Open
  question, §7: revisit if a timm backbone turns out to perform
  meaningfully better once there's real eval data — not worth
  over-deciding up front.)
- Output artifacts, written to a fresh `next_version_dir(..., prefix=
  "bike_type_classifier_")`-picked, never-overwritten
  `data/models/bike_type_classifier_v{N}/`: `weights.pt` (copied out of
  ultralytics' own `weights/best.pt`) + a `metrics.json` with per-class
  precision/recall/F1/support and a confusion matrix (computed by *our
  own* code via `sklearn.metrics` against the val split, not read from
  ultralytics' training-time metrics — keeps the artifact's shape stable
  regardless of what ultralytics version produced the weights), so it's
  immediately visible whether a class is actually usable yet. A
  human-readable per-class report is also printed to stdout.
- `--dry-run` prints the resolved dataset dir, base weights, target
  version dir, and exact `train()` kwargs without importing ultralytics
  or training anything — lets you sanity-check what a real run would do
  first.
- Smoke-tested end-to-end (fabricated 2-class/16-image dataset, 1 epoch,
  imgsz=32): real `ultralytics` train → weights copied to
  `weights.pt` → real `model.predict()` over the val split → our metrics
  code → `metrics.json` written with correct per-class numbers and a
  2x2 confusion matrix. Confirmed the "no dataset built yet" case prints
  a pointer to `build_bike_type_dataset.py` and exits cleanly rather than
  crashing.
- **Promotion rule** (shared pattern with phone classifier, see §6.2): a
  new version only replaces the production version if it doesn't regress
  any class's recall/precision below the current version's, evaluated on
  the same held-out validation split. **Deliberately not implemented by
  this script** — there's only one real trained version to date, so
  "compare against the previous version" has nothing to compare against
  yet; this is the next slice once that's no longer true.


**2.5.6 Inference integration — IMPLEMENTED (2026-07-27)**

- `vision/bike_type_classifier.py`'s `BikeTypeClassifier` wraps one
  trained version for inference: `load_latest()` finds the
  highest-numbered `data/models/bike_type_classifier_v{N}/weights.pt`
  (reusing `dataset.latest_version_dir`, the same lookup
  `train_bike_type.py` itself uses), lazy-loads the actual `ultralytics`
  model only on the first real `predict()` call, and never raises —
  every failure mode (no trained version yet, missing weights file,
  load error, a bad prediction) degrades to the same blank `("", "")`
  the pipeline already wrote before this feature existed.
- `EventLogger.__init__` takes an optional `bike_type_classifier=`
  instance (constructed by the caller, same "caller owns the expensive
  model" pattern as `pose_model`/`detection_model`).
  `_finalize_pending_crossing` calls `.predict(bike_crop)` on the exact
  same in-memory crop already computed for the crop/thumb save — even in
  a `--no-save-crops --no-save-thumbs` diagnostic run, since computing
  the crop and saving it to disk are independent concerns — and writes
  the returned `(label, source)` straight into `bike_type`/
  `bike_type_source`, e.g. `bike_type_source = "model:bike_type_classifier_v1"`
  so any prediction can always be traced back to exactly which trained
  version produced it.
- `run_vision.py` wires this in automatically: `classify_bike_type=True`
  by default, loads whichever version is latest via `load_latest()`
  unless `--bike-type-weights` points at a specific `weights.pt`, and
  `--no-bike-type-classify` disables it entirely (bike_type stays blank
  for 100% manual review, exactly pre-§2.5.6 behavior). Both flags are
  picked up automatically by the run-launcher's generic
  `parser._actions` introspection (§2.8.3) — no launcher changes needed.
- **Fallback if no model trained yet**: leave both columns blank, exactly
  as today — never fabricate a guess.
- No separate low-confidence routing needed anymore (2026-07-25): every
  crossing already gets a row + review pass via §2.7's redesign, so a
  low-confidence `bike_type` guess is reviewed the same way a
  high-confidence one is — the reviewer just sees it prefilled and can
  correct it, same as any other field.
- Tested in `python/tests/test_events.py` via a fake classifier stand-in
  (no `ultralytics`/model-loading cost): confirms a real
  `maybe_queue_crossing` → `add_frame` → `finalize_all_remaining` cycle
  actually invokes `.predict()` with a real non-empty crop and writes its
  return value to the finalized CSV row, that a `None` classifier (the
  default) leaves both columns blank, and that the classifier still runs
  even when `save_crops`/`save_thumbs` are both off.


**2.5.7 Retraining loop**

- Versioning convention: `data/models/bike_type_classifier_v{N}/`, never
  overwritten — old versions stay on disk for A/B comparison.
- Each new labeling batch (more crops labeled) triggers: rebuild dataset
  (new version) → retrain (new model version) → evaluate against the
  *previous* version's validation performance → promote only if it doesn't
  regress (§6.2).

### 2.6 Camera profiles

**Target design:** a small per-camera-setup profile (plain JSON file)
capturing:

- Frame size (or auto-detected from the video itself — ratios already do
  this correctly today, keep that pattern).
- **A list of tripwires** (§2.3), each an entry like:
  ```
  {
    "name": "main_flow",
    "start_ratio": [0.5, 0.0],
    "end_ratio": [0.5, 1.0],
    "rule": "bidirectional",        // or "counting_only" / "unconditional_wrong_side"
    "trap_side": null,              // required only for unconditional_wrong_side
    "triggering_anchors": "corners" // or "center" — see §1.2 #4
  }
  ```
  Any number of entries, in any mix of rule types, evaluated in list order
  per §2.3's "first line to claim a track_id wins" rule — list order
  matters if two lines could plausibly claim the same track_id on the same
  frame; put trap-style lines earlier in the list if that's ever a real
  ambiguity on a given camera's footage.
- Any other camera-specific tuning that turns out to be needed once this is
  actually pointed at a second camera setup (don't over-design this section
  speculatively — add fields as real second/third camera setups actually
  need them).

**Authored via the profile editor tool (§2.8.1), not by hand.** Switching
to a new camera angle later = draw a new set of lines in the editor and
save a new profile file — not edit `config.py` constants and re-eyeball a
debug overlay.


### 2.7 Evidence & human review system

**Redesigned 2026-07-25.** The original design (§2.7.2's `review_queue.csv`,
one row per *flagged* event, `pending`/`confirmed`/`rejected`/`uncertain`
statuses) is **retired**. It's kept below, struck through in spirit but not
literally deleted, because the reasoning that replaced it is worth keeping
visible (see §8's changelog entry for the full "why"). The short version:
only reviewing algorithmically-flagged events means the published
wrong-way/phone-use *rates* still rest entirely on the algorithm's own
unreviewed guess for every OTHER crossing (the ones it didn't flag) — which
is precisely the "just trust the model" failure mode §0.2 exists to rule
out. The fix: **review every crossing**, and make the algorithm's guess an
editable *prefill* rather than a pass/fail gate.

**Target design:**

**2.7.1 Evidence clips — one per crossing, not one per flag**

For **every tripline-claimed crossing** (not just a flagged one), save a
**short video clip** (a few seconds before/after the triggering frame,
cropped/padded around the track using box history already being recorded)
in addition to (not instead of) the existing still crop/thumbnail. A single
still is often ambiguous; a few seconds of motion usually isn't. Clips are
keyed by `bike_id` **alone** (not `(bike_id, flag_type)`) — a bike is only
ever claimed by a tripline once, so it only ever needs one clip, covering
whatever the tripline/phone-signal state looked like around that one
moment. Written to `data/output/clips/<video_stem>/bike_<id>.mp4` (see
`vision/clips.py`).

**The clip is purely a human-review artifact (2026-07-31).** The phone
classifier no longer reads it — judgment happens at the crossing, from
the same in-memory crops the clip is encoded from (§2.4,
`vision/rider_crops.py`). What the clip is *for*: a reviewer judging the
row, and the dataset builder extracting training frames from reviewed
rows (§2.4.1). A run with `--no-save-clips` therefore still judges phone
use; it just leaves reviewers nothing to review the judgment against.

**2.7.2 `events.csv` IS the review queue — no second file**

There is no separate `review_queue.csv` anymore. `events.csv` (§3) is a
one-row-per-crossing table; every row already carries the pipeline's own
best guess at `direction`/`phone_flag`/`bike_type` the moment it's written,
plus `clip_path` (§2.7.1) and a `review_status` that starts `"pending"` for
every single crossing (there's no `"n/a"`/unflagged case anymore — see §3).
The review tool (§2.7.3) reads and corrects that same row directly. This
also removes an entire class of bug this rebuild's earlier draft was
exposed to: two files that could disagree about the same event no longer
exist.

**2.7.3 Review tool — prefilled, editable, one-keystroke confirm**

A local Flask app (`python/tools/review_tool/app.py`) + single-page UI:

- Shows that row's evidence clip (autoplay, loop) plus a full-resolution
  still crop (`GET /api/crop`, added 2026-07-26 — the clip is downscaled
  ~0.5x for encoding efficiency, the still is sharper for judging
  `bike_type`) alongside the algorithm's own prefilled
  `direction`/`phone_flag`/`bike_type` guess as **editable clickable
  button groups** (one button per option, 2026-07-26 usability pass —
  originally a dropdown/checkbox/dropdown, replaced because a button group
  is always exactly one click, never "open, scan, click") — not read-only
  text. A reviewer who spots a wrong guess corrects it right there rather
  than rejecting the whole row and re-entering everything from scratch.
  Every option also carries a single-key hotkey (shown as a badge on its
  button and listed in an on-page "Keyboard shortcuts" legend), so a
  reviewer can set every field without touching the mouse at all.
  Every `bike_type` option also carries a **colour** (2026-07-30) — a dot
  on its button always, the button's fill when selected. See §8's
  2026-07-30 entry for where the two Citi Bike blues come from.
- **Live readout over the clip** (2026-07-30) — the current
  `direction`/`phone_flag`/`bike_type` values drawn as chips on the video
  itself, in the same colours as the buttons. It follows from the hotkeys
  above: because a practised reviewer sets these without looking, the
  controls spend their time being *read* rather than pressed, and reading
  them across the card meant looking away from the rider and back on every
  row. Strictly a readout — it takes no clicks and cannot intercept one
  (the controls stay in the info pane); `h` hides it. On a row where the
  reviewer has **overridden** the model it additionally shows what the
  model said, read from §3's write-once `bike_type_pred`/`phone_flag_pred`
  — the one case where the algorithm's own guess is otherwise no longer
  visible anywhere on screen.
- **"Confirm" (Enter or `c`)** saves whatever the controls currently show
  — whether or not the reviewer touched anything — and stamps
  `reviewed_by`/`reviewed_at` + `review_status="reviewed"`, then
  auto-advances to the next pending row. If the algorithm was already
  right, a reviewer never needs to touch a single control — just hit
  Confirm. This is the fast path that makes reviewing *every* crossing
  (§2.7's whole motivation) actually feasible at volume, not just
  reviewing the algorithm's own flagged subset.
- **"Mark phone moment" (`m`)** (2026-07-29) — the one place the fast path
  above does *not* apply. When `phone_flag` is set to `True`, the reviewer
  scrubs the evidence clip to the frame where the phone use is clearest
  and marks it; that clip timestamp is saved into `phone_evidence_times`
  (§3) and becomes an anchor for phone-classifier training frame
  selection (§2.4.1). The clip therefore carries native `<video>` controls
  (a draggable scrub bar), plus keyboard equivalents so the mouse stays
  optional: `space` play/pause, `,`/`.` step one frame back/forward, `m`
  mark. Marking pauses the clip on the marked frame, and every marked time
  is listed next to the control, so the reviewer can see exactly what they
  anchored. `phone_flag=False` rows need no marking at all (any frame of a
  rider not using a phone is a valid negative), so the control only
  appears for positives.
  - **The crossing window is drawn on a clip timeline (2026-07-31)** — a
    strip under the video showing the whole clip with the judged window
    (§2.4) highlighted, each mark as a tick (dimmed when outside the
    window), and a click-to-seek playhead. It exists because the
    at-the-crossing policy is invisible in the native `<video>` scrubber.
    Marking outside the window **warns but does not block** — the mark is
    saved (the truncation mapping is fuzzy at the edges, so the dataset
    builder makes the final call, §2.4.1), with a note that an
    off-crossing mark trains nothing and that phone use visible *only*
    outside the window should be reviewed as `no phone`. The window
    bounds come from `/api/meta`, not a second hardcoded copy of the
    policy.
  - **Several moments can be marked** for one crossing when the phone use
    looks genuinely different at each (§2.4.1), up to
    `PHONE_EVIDENCE_MAX_MARKS`; **shift+`M` clears them all** and starts
    over. Clear-all rather than remove-one is deliberate: mid-review,
    "scrap these and re-mark" is easier to reason about (and to bind to one
    key) than selecting which of several marks to delete. A mark landing
    within `PHONE_EVIDENCE_WINDOW_SEC` of an existing one is rejected with
    a note saying so, rather than silently collapsed, so the reviewer
    learns the rule instead of wondering where their mark went.
  - **Confirm is refused for a `True` row with nothing marked**, in the UI
    *and* in `POST /api/save` (400) — belt and braces, so a positive can
    never reach `events.csv` with no training anchor regardless of who is
    calling the endpoint. The single exception is a row whose clip failed
    to load: there is no frame to scrub to, so the save is accepted with
    a blank `phone_evidence_times` rather than locking the reviewer out of
    recording a phone use they can plainly see in the still crop. That row
    simply contributes no positive training frames.
  - Switching `phone_flag` back to `False` discards every mark; revisiting
    an already-marked reviewed row (via "Show all") pre-loads its saved
    marks, so re-confirming an unrelated correction never forces a re-mark.
    `api_save` normalizes what it stores (sorted, deduped, capped) rather
    than trusting the client, and a save payload that omits the field
    entirely keeps whatever the row already had.
- **"Undo last confirm" (`u`)** (2026-07-26): reopens whichever row was
  most recently confirmed — reverting its `review_status` back to
  `"pending"` via `POST /api/unreview` — so a fat-fingered Confirm can be
  walked back in one keystroke instead of switching to "Show all" and
  hunting for the row by hand. One-shot (no multi-step undo history);
  does not attempt to restore the algorithm's original pre-review guess,
  only reopens the row with whatever was last saved.
- **Resumable**: defaults to only showing `review_status=="pending"` rows
  (`GET /api/rows`) — quitting and relaunching later picks up exactly
  where you left off. An explicit "Show all" toggle (`?all=1`) is the only
  way to revisit/correct an already-`"reviewed"` row.
- `POST /api/save` is the **only** thing in the whole pipeline allowed to
  rewrite an already-on-disk `events.csv` row for reasons other than the
  pipeline's own dirty-row reconciliation (`events.py`'s
  `reconcile_dirty_rows`, §6.1) — a human review decision is a
  deliberately different, human-driven kind of correction from that
  automated one. (`POST /api/unreview` is the one narrow exception,
  purpose-built for the Undo action above — it only ever resets
  review_status/reviewed_by/reviewed_at back to their pending defaults,
  never touches direction/phone_flag/bike_type.)
- Reuses `config.CSV_FIELDNAMES`/`EVENT_REVIEW_STATUSES`/
  `BIKE_TYPE_CLASSES` — the exact same schema `vision/events.py` itself
  writes — rather than a second, parallel definition that could drift.
- Launched on-demand from the batch-run launcher's "Review flagged events"
  button (§2.8.3), or directly: `python3 python/tools/review_tool/app.py
  [--data-dir data/output]`.


**2.7.4 What counts as "reviewed" in the published numbers**

Nothing cited in the story should come from a `"pending"` row. The
published `direction`/`phone_flag`/`bike_type` for every crossing is
whatever's on its row once `review_status=="reviewed"` — the algorithm's
own prefilled guess for any field a reviewer didn't need to touch, or the
reviewer's correction for any field they did. Because review now covers
every crossing rather than a flagged subset, the story's methodology
footnote can report a real, whole-dataset number directly (*"N total
crossings, all human-reviewed"*) rather than a flagged-precision estimate.

**2.7.5 What does NOT need review**

Nothing is exempt anymore (this is the actual change from the original
design, §2.7's intro above) — every tripline-claimed crossing gets exactly
one clip and one row, and every row starts `"pending"`. The only thing NOT
reviewed is a track that never got claimed by any tripline at all (never
crossed, never entered a trap zone) — there's no event for it in the first
place, so there's nothing to review.

**2.7.6 Feedback loop**

Every reviewed row (`review_status=="reviewed"`) is a labeled example for
both the phone-use classifier (§2.4) and the bike-type classifier (§2.5) —
`events.csv` itself is now the shared labeled dataset for both, via its
`phone_flag`/`bike_type` columns once reviewer-confirmed. See §2.5.3 for
why this also means there's no separate bike-type labeling tool anymore.


### 2.8 Tripline profile editor & live batch-run preview (tooling)

**Target design** — three small, deliberately decoupled pieces, all living
in the same local web app (a full job-launcher/dashboard was considered
and initially tabled, see §8, then un-tabled once its design was worked
out — see §2.8.3):

**2.8.1 Line-drawing editor** — *"Tripwire editor" in the UI as of
2026-07-30; see §8. The rename is user-facing only: the directory,
`vision/triplines.py`, and the profile JSON's `lines` key are unchanged.*

A small local web app (`python/tools/profile_editor/`) — Flask backend +
a single-page canvas UI, no build tooling required:

- Point it at a folder of source videos; pick one; grab (or scrub to) a
  frame via `cv2.VideoCapture`.
- Draw a line on the canvas; per line, set its name, `rule` type (§2.3:
  `counting_only` / `bidirectional` / `unconditional_wrong_side`), trap
  side (for `unconditional_wrong_side`), and list position (order
  matters — §2.3's "first line to claim a track_id wins" is evaluated in
  list order).
- "Save" converts canvas pixel coordinates to ratio coordinates and writes
  the camera profile JSON (§2.6's schema). Existing profiles load back in
  for further editing.
- This becomes the sole way profiles get authored going forward,
  superseding hand-typed ratio tuples in `config.py` entirely.
- **Opened from the launcher (2026-07-30)**: a "Tripwire editor" button sits
  beside §2.8.3's "Camera setup" dropdown — the dropdown lists exactly the
  profiles this tool authors, so the two belong together. Launched as a
  tracked subprocess on a fresh ephemeral port, like the review tool, which
  is why `app.py` gained `--port` and turned the debug reloader off.

**2.8.2 Minimal live preview during batch runs**

Deliberately NOT a full job-launcher/dashboard — just enough to "keep an
eye on" a multi-hour run already in progress from another terminal:

- The batch pipeline, every N frames, overwrites one file (e.g.
  `data/output/_preview/<video_stem>_latest.jpg`) with whatever
  `annotated_frame` it already builds that iteration for the segmented
  output video — one extra cheap JPEG write, no new code path.
- Progress (`frame_count`/`total_frames`) is already written to the
  existing checkpoint file (§1.1, `checkpoint.py`) — nothing new needed
  there.
- A second, very simple page in the same small web app: an `<img>` that
  reloads itself every ~1-2s (plain `setInterval` + a cache-busting query
  param — no MJPEG/websocket infrastructure) plus the current
  frame/total read from the checkpoint file. Open it, glance
  occasionally, close it — zero effect on the pipeline either way, since
  it only ever reads files the pipeline was already writing.
- **Out of scope for this piece specifically**: starting/stopping/queuing
  batch runs from the browser, live subprocess control. That's its own
  follow-on piece — §2.8.3 below — kept deliberately separate so this
  read-only preview stayed small and landable on its own; see §8 for the
  history of that decision.

**2.8.3 Batch-run launcher (GUI)**

The follow-on tabled by §2.8.2 above, now designed: a third page in the
same small local web app (`python/tools/run_launcher/`) that actually
kicks off a `run_vision.py` run from the browser instead of hand-typing a
CLI invocation, and watches it live.

**Multi-video queue (2026-07-26 addition)** — the `--input` field is no
longer a single dropdown; it's a checkbox list (any number of videos
tickable at once, plus an "All" / "None" / "to_process/ only" shortcut
toolbar). Hitting **Run** with N videos checked queues N jobs — all other
form fields are shared across every job in that queue. Still only **one
`run_vision.py` subprocess alive at a time** (sequential, never
parallel — this is a personal local tool sharing one GPU/MPS device, not
a distributed scheduler): the backend holds the whole job list
server-side and runs it start-to-finish, one video after another, over a
single long-lived streamed HTTP response (a `===== [i/N] label =====`
header is printed before each job's own stdout/stderr, so the log panel
reads like N terminal sessions back to back). `/api/status` reports each
job's `label`/`status` (`pending` / `running` / `done` / `error` /
`stopped`) so the frontend can render a small queue panel underneath the
Run/Stop controls, independent of the log text — this also means a
freshly-reloaded page mid-batch can still show which job is currently
running. **Stop** terminates whichever job is currently running AND
marks every still-`pending` job in that queue `stopped`, so the whole
queue drains rather than continuing on to the next video — there is no
"skip just this one video" control, only "stop the whole queue." See
`python/tests/test_run_launcher.py` for the regression coverage (queued
jobs run strictly sequentially/in-order; a failed job is reported
`error` without crashing the rest of the queue; `/api/run` returns `409`
if a run is already in progress; `/api/stop` marks pending jobs
`stopped`).


- **The form is generated by introspecting `run_vision.py`'s own
  `ArgumentParser`, not hand-described a second time.** `run_vision.py`
  exposes a `build_parser()` function (constructs the parser without
  parsing); the launcher's backend walks `parser._actions` and serializes
  each flag — option string, `dest`, help text, default, required-ness,
  and a widget type inferred from the action class/`type=` (`store_true`/
  `store_false` → checkbox, `type=int`/`type=float` → number, `choices=`
  → dropdown, else → text) — into a `/schema` JSON endpoint. The frontend
  renders the entire form from that JSON. This is a deliberate choice so
  the GUI can never drift out of sync with the CLI it's driving: add,
  remove, or change a flag on `run_vision.py` and the launcher picks it up
  on next page load with zero launcher-side edits. (Caveat: this relies on
  argparse's semi-private `_actions` attribute — stable in practice, but
  isolated to one small serializer function so it's a one-spot fix if that
  ever changes.)
- An optional, purely additive **enrichment map keyed by `dest`** upgrades
  specific fields to something nicer than the generic fallback — e.g.
  `input` becomes a dropdown populated from `data/input/video/` (reusing
  §2.8.1's existing video-listing logic), `profile` becomes a dropdown of
  `data/camera_profiles/*.json`. A flag with no enrichment entry still
  renders correctly from its generic widget type — enrichment is never
  required for the GUI to work.
- A **live command preview** (read-only text + copy button) rebuilds the
  actual `python3 python/run_vision.py ...` invocation as fields change,
  emitting only flags that differ from their schema default — also fully
  generic, since it's just diffing current values against the same schema
  the form was built from.
- **Run** spawns the process and streams its stdout/stderr back into a log
  panel in the browser as it runs (not just at the end). **Stop**
  terminates it. One run at a time. This also happens to double as a
  convenient way to exercise the crash-resilience segmenting design
  (§1.1) on demand — hitting Stop mid-run is a real interrupted-run test,
  not just a simulated one.
- A **"Review flagged events" button** launches `tools/review_tool/app.py`
  (§2.7.3) as a SEPARATE tracked subprocess from the run above — so a batch
  run and the review tool can be up at once without contending for the
  single-run-at-a-time slot. It's idempotent (a no-op if already running)
  and remembers the `--data-dir` of whichever run was most recently started
  from this launcher, so the review tool opens pointed at that same
  `events.csv` without retyping the path. A **Stop** button next to
  it tears the review tool down independently.
- A **"Retrain bike-type model" button** (2026-07-25) chains
  `training/build_bike_type_dataset.py` then `training/train_bike_type.py`
  as a two-job queue via `/api/train_bike_type`, reusing the exact same
  `_current_proc`/`_jobs`/`_proc_lock`/`_stop_requested` machinery as the
  batch-run queue above — so a retrain and a batch run can never happen
  concurrently (they'd contend for the same GPU/MPS device), and the
  existing queue panel/Stop already work for it unchanged. If the
  dataset-build step fails/declines (e.g. not enough reviewed images for
  any class yet), the training step is marked `skipped` rather than
  attempted.
- A **"Retrain phone model" button** (§2.8.4) chains
  `training/build_phone_dataset.py` then `training/train_phone_use.py`
  as a two-job queue via `/api/train_phone_use`, reusing the exact same
  `_current_proc`/`_jobs`/`_proc_lock`/`_stop_requested` machinery as the
  bike-type retrain queue above — so a phone retrain, a bike-type
  retrain, and a batch run can never happen concurrently (they'd contend
  for the same GPU/MPS device), and the existing queue panel/Stop already
  work for it unchanged. If the dataset-build step fails/declines (e.g.
  not enough reviewed positive examples yet), the training step is
  marked `skipped` rather than attempted.




- **Multi-video queuing is now in scope** (see "Multi-video queue" above,
  2026-07-26) — this line originally read "still explicitly out of
  scope: multi-job queuing/scheduling"; that's been superseded by the
  queue feature described above. What's still explicitly out of scope:
  running more than one `run_vision.py` subprocess **concurrently**
  (parallel jobs), remote execution, and any cross-launcher-session
  persistence of the queue (it's an in-memory list on the Flask process —
  restarting the launcher clears it, same as it always cleared the
  single in-progress run).

**2.8.4 Retrain phone model — button wiring**

The launcher's **"Retrain phone model" button** (§2.8.3) triggers the
same two-job dataset-build → train pipeline described in §2.4.1, via
`/api/train_phone_use` — the exact same shape as the "Retrain bike-type
model" button. There is no separate exploratory UI for phone detection: a
trained classifier's quality is evaluated the same way bike-type's is
(per-class precision/recall/F1/confusion matrix on a held-out split,
written to `data/models/phone_classifier_v{N}/metrics.json`, plus the
reviewed-slice cross-check in §5.3), not by hand-sweeping thresholds
against a signal-feature CSV. See §2.4.1 for the pipeline itself.

There WAS such an exploratory UI, briefly: an **"Improve phone detection"**
button opening `tools/phone_tuner/app.py`, ~15 live sliders over the old
heuristic's thresholds with a precision/recall scoreboard replayed against
a recorded `phone_features.csv`. It was deleted 2026-07-29 with the
heuristic (§2.4). Worth recording *why* it isn't coming back in another
form: the tuner made the tuning loop faster, but the thing it made faster
was a human guessing threshold values — and the §2.4 redesign exists
precisely because that search doesn't converge on this problem. The
equivalent loop now is "review more crossings, hit Retrain" and the numbers
that judge it come from a held-out split, not a scoreboard over the same
data the thresholds were fitted to.



---



## 3. events.csv Schema (target)

**Redesigned 2026-07-25** alongside §2.7 — this is the actual column order
`vision/config.py`'s `CSV_FIELDNAMES` writes today; one row per
tripline-claimed crossing, no separate `review_queue.csv` (§2.7.2):

| column | status | meaning |
|---|---|---|
| `event_id` | existing | `<video_stem>_bike<id>` |
| `video_source` | existing | |
| `track_id` | existing | |
| `crossed_frame` | existing | |
| `crossed_time_sec` | existing | |
| `direction` | existing, **new semantics** | the ALGORITHM's prefilled guess at write time, set by whichever tripline first claimed this track_id (§2.3) — `correct` / `wrong` / blank (if claimed by a `counting_only` line); overwritten with the reviewer's confirmation/correction once `review_status="reviewed"` (§2.7.3) |
| `claimed_by_line` | **new** | name of the tripline that first claimed this track_id (§2.3), e.g. `"main_flow"` or `"bottom_right_corner"` — for triage/tracing; always reflects the algorithm's own claim, never edited by the review tool |
| `phone_flag` | existing, **new semantics** | the trained classifier's prefilled guess (§2.4) at write time; overwritten with the reviewer's confirmation/correction once `review_status="reviewed"` (§2.7.3) — the reviewer-confirmed value is the ground truth used to retrain future classifier versions (§2.4.1). **Means "using a phone AT the crossing"** (2026-07-31, §2.4): a rider who stops to phone before/after the line is `False`, and only the `PHONE_JUDGE_WINDOW_BEFORE/AFTER_SEC` window is ever judged. Note this column is the CURRENT BEST value, not a permanent record of what the algorithm said — see `phone_flag_pred` for that. |
| `phone_flag_pred` | **new** (2026-07-29) | the classifier's own guess, **write-once by the pipeline and never overwritten** — this is what makes §5.3's reviewed-slice cross-check computable. `phone_flag` and this column are identical until a reviewer corrects the row, after which `phone_flag` is the human's answer and this stays the model's. Blank (not `False`) when no model judged the crossing, so an absent prediction never reads as a confident negative |
| `phone_flag_prob` | **new** | the classifier's aggregated probability for this crossing (§2.4's per-frame probabilities collapsed by `PHONE_AGGREGATE_TOP_K`), 4dp; blank if no version was trained, or if the crossing window held no judgeable crops. Also the input to §5.3's per-crossing threshold sweep — which is why it's stored rather than just the boolean |
| `phone_flag_source` | **new** | e.g. `model:phone_classifier_v2` (§6.1). Blank means **no model judged this crossing at all** — not that one judged it negative. That distinction is the reason this column is written even for a `False` flag: `phone_flag` defaults to `False` in every freshly written row, so it alone can't tell a real negative prediction apart from an absent one (§2.4.1) |
| `phone_evidence_times` | **new** | clip timestamps (seconds, 3dp) the reviewer *deliberately marked* as the clearest phone-use frames when confirming `phone_flag=True` (§2.4.1, §2.7.3) — a `;`-separated ascending list (`"2.5;7.25"`), usually one element; a training frame-selection window is centered on each. Blank for `False` rows, for any row not yet reviewed, and for the one edge case of a `True` row whose clip wouldn't play. Written only by the review tool's `api_save` (which sorts/dedupes/caps it), never by the pipeline — and deliberately not part of `EVENT_EDITABLE_FIELDS`, since there is no algorithm prefill here for a human to correct. Marks should land inside the crossing window (drawn on the review tool's clip timeline, §2.7.3) — the dataset builder drops marks outside it (§2.4.1) |
| `crop_path` | existing | |
| `thumb_path` | existing | |
| `clip_path` | existing | the evidence clip for this crossing (§2.7.1) — every crossing gets exactly one; may be filled in slightly after the row is first written (`EVENT_RECONCILABLE_FIELDS`, §6.1) if the clip takes longer to encode than the row took to finalize |
| `review_status` | **new** | `pending` / `reviewed` (§2.7.3, `EVENT_REVIEW_STATUSES`) — every crossing starts `pending`; there is no `n/a`/unflagged case, since every crossing gets reviewed |
| `reviewed_by` | **new** | free-text, blank while `pending` |
| `reviewed_at` | **new** | ISO timestamp, blank while `pending` |
| `bike_type` | existing | the algorithm's prefilled guess once a bike-type classifier exists; overwritten with the reviewer's confirmation/correction once reviewed. One of `BIKE_TYPE_CLASSES` (§2.5). Note this column is the CURRENT BEST value, not a permanent record of what the algorithm said — see `bike_type_pred` for that. |
| `bike_type_source` | existing | e.g. `model:bike_type_classifier_v3` |
| `bike_type_pred` | **new** (2026-07-29) | the classifier's own guess, write-once by the pipeline and never overwritten — the `bike_type` counterpart of `phone_flag_pred` above, and for the same §5.3 reason |
| `created_at` | existing | |

---



## 4. Migration/Rollout Plan

Phases, in dependency order. Each phase should be independently landable
and testable — don't let a later phase block an earlier one from shipping.

1. **Phase 1 — Read Spec**
2. **Phase 2 — Unified detection/tracking.** Single tracked call
3. **Phase 3 — Tripline profile editor tool (§2.8.1).** Land this before
   the wrong-way rewrite: the rewrite's whole value depends on being able
   to actually draw and iterate on line placement quickly.
4. **Phase 4 — Wrong-way rewrite.** Generalized N-tripline system (§2.3):
   `counting_only` / `bidirectional` / `unconditional_wrong_side` rule
   types, first-line-to-claim-a-track_id-wins semantics (a direct
   generalization of the current code's existing shared
   `crossed_tripwire_ids` behavior, extended from 2 hardcoded lines to
   however many a profile defines). Uses profiles authored by Phase 3's
   editor. Depends on Phase 2's class-merge dedup (protects every line
   uniformly, §2.3) but NOT on sustained multi-frame tracking —
   deliberately needs only single-frame side-tests, robust to the same ID
   churn that a displacement-vector or zone-based approach would be
   vulnerable to.
5. **Phase 5 — Evidence & review system.** Clip generation + per-crossing
   review directly against `events.csv` (§2.7, redesigned 2026-07-25 —
   see §8's changelog entry; there is no separate `review_queue.csv`).
   Should land before or alongside Phase 6/Phase 7 classifiers, since it's
   the mechanism that generates their training data.
6. **Phase 6 — Bike-type training pipeline.** Dataset builder, training
   script, inference integration (§2.5) — no separate labeling tool
   anymore; the per-crossing review tool (§2.7.3) IS the labeling
   mechanism (§2.5.3). Depends on Phase 2 (crop capture must actually
   include all 5 categories — check scooters specifically, §2.5.1) and
   benefits from Phase 5 (review-driven active learning).
7. **Phase 7 — Phone-use classifier.** Train v1 once Phase 5's
   per-crossing review has accumulated enough reviewed examples (§2.4);
   until then, `phone_flag` stays blank for 100% manual review, exactly
   like `bike_type` before Phase 6's classifier existed (§2.5.6).


8. **Phase 8 — Live batch-run preview (§2.8.2).** Periodic latest-frame
   JPEG write + simple auto-refreshing viewer page in the same small web
   app as Phase 3's editor. Low priority, purely additive — can land any
   time after Phase 2 (only needs `annotated_frame` and the existing
   checkpoint file, both already present by then).
9. **Phase 9 — Batch-run launcher GUI (§2.8.3).** A page in the same small
   web app that generates its form by introspecting `run_vision.py`'s own
   `ArgumentParser` (a new `build_parser()` export), then runs/streams/
   stops a real batch run from the browser. Depends only on that argparse
   export and Phase 3's app shell — independent of the ML phases (6/7);
   can land any time.

---

## 5. Testing & Validation Strategy

### 5.1 Regression tests (pytest)

Port the diagnosed-bug scripts into real tests under `python/tests/`:

- `_diag_confirm_root_cause.py` → `test_untracked_frame_bid_handling.py`
  (bug #3, §1.2)
- `_diag_bike_ids.py`, `_diag_scan_none_ids.py`, `_diag_scan_idbugtest.py`,
  `_diag_idbugtest.py` → consolidate into whatever they were each actually
  checking (read each before porting — some may be exploratory rather than
  a fixed assertion; those become documentation/notes rather than tests).

### 5.2 A/B validation (pipeline changes)

Continue the pattern the repo already uses (previous versions vs current): before any new
tracking/detection change becomes the default, run it against the same set
of test clips as the previous version and diff crossing counts / directions
/ phone flags. Formalize this as a small script that runs both versions and
prints a diff, rather than manual comparison.

### 5.3 Classifier evaluation (phone-use, bike-type)

- Held-out validation split (§2.5.4's dataset builder pattern, applied to
  both classifiers).
- Per-class precision/recall/F1 + confusion matrix reported on every
  training run.
- Real-world precision is additionally cross-checked against the reviewed
  slice of `events.csv` (`review_status=="reviewed"`, §2.7.4) — comparing
  each classifier's prefilled guess against the reviewer's final
  value for that row — this is the actual ground truth that matters for
  the story, not just held-out-split performance.
  **Implemented 2026-07-29**: `vision/reviewed_accuracy.py` +
  `training/evaluate_reviewed_slice.py`.
  - **Why the two numbers genuinely differ, and why this one is the one to
    trust.** A val split is drawn from the same reviewed pool the model
    trained on and then deliberately reshaped by the dataset builder — the
    negative-frame cap and the positive oversampling both push it away from
    the real distribution. The reviewed slice has had nothing done to it:
    it's every crossing a human looked at, in the mix the footage actually
    contains. Precision moves with base rate, and a val split has had the
    base rate engineered out, so a phone-use classifier can post excellent
    val precision on a 3:1 capped split and still be wrong most times it
    fires in a world where phone use is 1-in-50.
  - **This required a schema change to be computable at all** (§3's
    `bike_type_pred`/`phone_flag_pred`). The review tool writes the
    reviewer's value into the same column the prefill occupies, so the
    algorithm's guess was destroyed the moment a human touched the row —
    there was nothing left to compare against. The guess now gets its own
    write-once column.
  - **Coverage is reported as a first-class number, not assumed.** Every row
    reviewed before those columns existed has a blank guess and can never
    contribute, so the report leads with "N of M reviewed rows" and names
    what it excluded and why. High agreement over a handful of rows is not
    evidence, and that's exactly the state immediately after this landed
    (0 of 164).
  - The actionable output is the ranked **disagreement list** ("model said
    `regular_citibike`, human said `electric_citibike`, 14 times"), not the
    F1. The F1 tells you whether there's a problem; the list tells you what
    it is.
- **Per-crossing threshold sweep (2026-07-31)**: `vision/threshold_sweep.py`
  + `training/sweep_phone_threshold.py`. `PHONE_DECISION_THRESHOLD` must be
  read off THIS table, never metrics.json's — the trainer's sweep is
  per-FRAME over the val split, while the deployed decision thresholds the
  per-crossing AGGREGATE (§2.4), a genuinely different distribution.
  Measured on v1: per-frame said P=.558 at 0.7; the per-crossing truth over
  the same reviewed footage was P=.317, which is how a run flagged 82
  crossings with 56 of them false. The tool sweeps every judged crossing's
  `phone_flag_prob` (already in events.csv — no re-inference) against
  reviewed truth and recommends max-recall-subject-to-a-precision-floor
  (`PHONE_SWEEP_MIN_PRECISION`), §2.4's policy made mechanical; "no
  threshold clears the floor" is reported as a finding (needs data, not
  tuning), which is exactly v1's state.
  - **`--labels-csv`** joins an EXTERNAL reviewed events.csv as the truth
    side by `event_id` — the fresh-run case, where predictions live in the
    live file and human labels in an earlier pass's backup. The join's
    validity is itself reported: `event_id` embeds the tracker's bike id,
    which only matches across runs when tracking reproduced it, so high
    `unmatched_*` counts mean the whole comparison is invalid, not merely
    smaller.
  - **Two caveats on any sweep read today**, recorded so nobody trusts the
    numbers further than they go: v1's only labelled footage is the video
    it was trained on (true held-out performance is unknown until new
    footage is labelled), and pre-/post-redesign probabilities aren't
    comparable (window-restricted sampling shifts the aggregate's
    distribution — re-sweep after any sampling change, and sanity-check the
    clip-vs-memory frame difference noted in §2.4 once).


---

## 6. Cross-Cutting Rules

### 6.1 Model versioning

Every model-produced value in `events.csv` carries a way to trace exactly
what produced it — `bike_type_source` for `bike_type` (e.g.
`model:bike_type_classifier_v3`), `phone_flag_source` for `phone_flag`
(e.g. `model:phone_classifier_v2`, alongside `phone_flag_prob` for the raw
probability that version produced, §3), `claimed_by_line` for `direction`
(which tripline rule produced it, §2.3). This is non-negotiable for the
"defensible in print" requirement — you must always
be able to answer "what produced this specific claim." Also covers: once a
row is reviewer-corrected (`review_status="reviewed"`, §2.7.3), the
`reviewed_by`/`reviewed_at` columns are themselves that trace for the
*final* published value — "a human reviewed and confirmed/corrected this on
this date," which supersedes whatever `*_source` says about the algorithm's
original guess.



### 6.2 Model promotion rule

A new classifier version (phone-use or bike-type) may replace the
production version only if, on the same held-out validation split used by
the previous version:

- No class's recall drops below the previous version's.
- No class's precision drops below the previous version's by more than a
  small tolerance (open question: exact tolerance, §8).

Otherwise, keep the old version in production and treat the new one as
still-in-progress. Never swap based on a single aggregate accuracy number
— a rare class (e.g. `scooter`) can be masked by an aggregate metric
dominated by common classes.

**Implemented 2026-07-29**: `vision/promotion.py` (the pure decision) +
`training/promote_model.py` (the CLI, `--kind phone|bike-type`).

- **"The same held-out validation split" is a real instruction, not a
  throwaway phrase — and it rules out the obvious implementation.** Diffing
  two `metrics.json` files does NOT satisfy this rule: each version's
  metrics were computed on its own dataset version's split, and the reason
  to retrain is that new reviewed crossings arrived, so the candidate's
  split is a different and usually easier, better-covered set of frames.
  That comparison measures two models on two different exams, and it's
  biased toward promoting rather than merely noisy. So the gate
  **re-evaluates the previous model on the candidate's val split**, which is
  the one extra inference pass that makes both numbers mean the same thing.
- **Known limitation, in the safe direction.** The candidate's val split may
  contain images the previous model trained on — a grouped split (§2.4.1)
  prevents leakage *within* a dataset version, not across two. So the
  incumbent can score better than it deserves, making the gate
  conservative: harder to promote, never easier. Correct bias for a gate
  whose job is refusing regressions. The unbiased read is §5.3's
  reviewed-slice check, drawn from data neither model was fitted to.
- **Recall gets zero tolerance; precision gets
  `MODEL_PROMOTION_PRECISION_TOLERANCE`** (0.02 to start — this is §8's open
  question, now with a starting answer). The asymmetry reflects what each
  failure costs: lost recall means the pipeline stops surfacing real events,
  and an event never surfaced is never reviewed, so no human pass can
  recover it. A precision dip costs reviewer time on a false flag, which
  §2.7.4's review catches by construction.
- **Two additional blockers**, both refusals rather than warnings: a
  **threshold mismatch** (precision/recall are incomparable across operating
  points, which is why §2.4.1 records the threshold in `metrics.json`), and
  a **label-set mismatch** (per-class comparison is undefined for the
  symmetric difference; a new class isn't a regression but isn't something
  this gate can rule on).
- **How "in production" is represented.** A promoted version carries a
  `promoted.json` marker in its own directory, containing the verdict that
  promoted it — so "why is this the production model" is answerable from
  disk later. `vision/promotion.py`'s `production_version_dir` resolves the
  highest *promoted* version, and both inference wrappers now use it instead
  of highest-`v{N}`. Before this, a worse retrain silently became production
  purely by having a bigger number.
  - **Migration rule**: a models directory where nothing has been through
    the gate falls back to highest-`v{N}`, so landing this did not
    un-deploy the already-serving `bike_type_classifier_v2`. As soon as any
    version is marked, unmarked ones stop being eligible — running the gate
    once is what opts a model in, with no config flag to forget.
  - The bar is the **promoted** version, not `N-1`: if v3 is refused, v4 is
    still measured against v2. Otherwise a slow slide passes one step at a
    time.

### 6.3 CSV-first, always

Every new data artifact in this system is CSV (or plain image/video files
referenced by a CSV row) — no exceptions, per §0.3. If a future need seems
to require a database, that's a signal to revisit this rule explicitly, not
to quietly introduce one.

---

## 7. Open Questions Log

Keep this section updated as decisions get made — move resolved items to a
dated changelog note rather than deleting them, so the reasoning stays
visible.

- [ ] **Scooter detectability**: does COCO-pretrained YOLO produce any
  usable box for a scooter at a reasonable confidence on real footage? If
  not, what's the plan (fine-tune sooner than otherwise planned? accept
  scooters are undercounted until then?). Blocks §2.5.1.
- [ ] **Minimum images per class** before trusting a bike-type label in
  training (proposed starting floor: ~20-30). Needs revisiting once real
  labeling volume exists.
- [ ] **Tripline placement/count/order per camera profile** — how many
  lines, where, and in what list order (matters for same-frame claim ties,
  §2.3) is inherently a manual "look at the footage" decision per camera
  setup, made via the profile editor (§2.8.1) — needs validation against
  real reviewed events once §2.7 is live, same as any other camera-
  specific tuning.
- [x] **Batch-run launcher/dashboard** — resolved 2026-07-25: un-tabled and
  designed as §2.8.3 (Phase 9, §4). Deliberately built around introspecting
  `run_vision.py`'s own `ArgumentParser` rather than re-describing its
  flags a second time in the GUI, so the launcher can't drift out of sync
  as CLI flags change — see §2.8.3 for the full schema/enrichment design.

- [~] **Precision tolerance for model promotion** (§6.2) — **starting answer
  2026-07-29**: `MODEL_PROMOTION_PRECISION_TOLERANCE = 0.02`, with recall
  given no tolerance at all (see §6.2 for why the two are asymmetric). Still
  open in the sense that 0.02 was chosen a priori: the right way to set it is
  to measure how much run-to-run noise a val split of this size actually has
  (retrain the same dataset under two seeds and look at the spread), which
  needs more trained versions than exist. Left as a flag
  (`--precision-tolerance`) so it can be revised without a code change.
- [~] **Phone-use classifier architecture** — **partially resolved
  2026-07-29**: backbone is YOLO11n-cls, the same one bike-type fine-tunes
  (`PHONE_CLASSIFIER_BASE_WEIGHTS`), chosen for CPU cost at clip-finalize
  time and because "is a phone visible" is an easier discrimination than the
  5-way bike taxonomy. Aggregation is the **K-th highest** per-frame
  probability (`PHONE_AGGREGATE_TOP_K = 2`), not mean or max — see §2.4's
  reasoning; mean dilutes a momentary positive, max lets one bad frame decide
  a crossing. Learned pooling was not attempted and shouldn't be until
  there's enough labeled data that the simple aggregate is the limiting
  factor. Still open: whether these hold up on a real trained v1, which is
  data-blocked (§2.4.1).
- [x] **Review tool UI form** — resolved 2026-07-25: built as a minimal
  local Flask webpage (`python/tools/review_tool/app.py`), matching the
  pattern already established by `tools/profile_editor/app.py` — reused
  rather than a terminal UI, since the "editable prefilled dropdown +
  autoplaying clip" interaction (§2.7.3) is meaningfully easier in a
  browser than a terminal.

- [ ] **Bike-type base model** — YOLO11-cls vs. a timm backbone; revisit
  once there's real eval data to compare (§2.5.5).

---

## 8. Changelog

- **2026-07-24**: Initial spec written, following full-pipeline review and
  planning discussion. Scope: full architectural rebuild across detection/
  tracking, wrong-way detection, phone-use detection, plus new bike-type
  classification and evidence/review system. CSV-only storage confirmed;
  local Apple Silicon compute confirmed as primary target.
- **2026-07-24 (revision)**: §2.3 wrong-way design revised through three
  drafts after review against real footage:
  1. A single frame-wide displacement vector per track (first-seen to
     last-seen center vs. one expected-flow vector) — **rejected**: can't
     represent "briefly wrong-way in one specific area, then turns and
     leaves frame," a real, observed pattern in this footage's
     bottom-right corner.
  2. Polygon zones + local per-zone displacement vector — **rejected**:
     requires sustained same-track_id history to compute a local vector,
     unreliable under track ID churn (a real, diagnosed failure mode,
     §1.2 #1).
  3. **Settled on**: generalizing the *existing* line-crossing mechanism
     (proven to already work; single-frame side-tests are inherently
     robust to ID churn) into a configurable N-tripline system with three
     rule types (`counting_only`/`bidirectional`/`unconditional_wrong_side`),
     where a track_id is claimed exactly once by whichever line's
     condition it satisfies first, chronologically — that single claim
     determines both its count and its direction together, with no
     separate decoupled bookkeeping needed. This is a direct extension of
     the current code's already-working shared `crossed_tripwire_ids`
     pattern (today hardcoded to exactly 2 lines) rather than a new
     mechanism. See §2.3, §2.6.
- **2026-07-24 (addition)**: New tooling scope added, §2.8 — a small local
  web app to (1) draw/edit/save tripline camera profiles over an extracted
  video frame, replacing hand-typed `config.py` ratio tuples, and (2)
  passively preview a batch run already in progress (latest annotated
  frame + checkpoint progress, auto-refreshed). Explicitly scoped down
  from a fuller "batch-job launcher/dashboard" idea (start/stop/queue runs
  from the browser) — that's tabled as a possible follow-on, not built
  now, to keep this phase small and landable on its own. Old standalone
  "Phase 7 — Camera profiles" folded into this tool (§2.8.1) and moved
  earlier in the phase order, since the wrong-way rewrite (§2.3) benefits
  from being able to author/iterate on lines quickly.
- **2026-07-25**: §2.8.2's tabled "batch-job launcher/dashboard" follow-on
  is un-tabled and specified as new §2.8.3 (Phase 9, §4) — motivated by
  needing a fast way to kick off and monitor the first full-length 4K
  stress-test runs without hand-typing CLI invocations. Deliberately
  designed around introspecting `run_vision.py`'s own `ArgumentParser` (a
  new `build_parser()` export) rather than re-describing its flags a
  second time in the GUI, so the launcher can't silently drift out of
  sync as CLI flags are added/changed/removed — see §2.8.3 for the
  schema/enrichment-map design. Also, separately: closed out Phase 5's
  evidence-clip encoder — `vision/clips.py` rewritten to encode every clip
  in one ffmpeg pass (frames piped straight to libx264/yuv420p/faststart)
  instead of writing OpenCV's browser-undecodable "mp4v" FourCC and
  re-transcoding it afterward, and to size each clip's crop from the
  median box dimensions across its capture window instead of locking to
  whichever frame happened to be written first; `CLIP_FOURCC`/
  `CLIP_TRANSCODE_H264` removed from `config.py` as dead config. Added
  `python/tests/test_clips.py`, the repo's first pytest-based regression
  test.
- **2026-07-25 (addition)**: Phase 9 launcher (§2.8.3) built, smoke-tested
  end-to-end (real subprocess spawn, live streamed stdout/stderr, 409
  already-running lock, SIGTERM stop), and given a "Review flagged events"
  button that launches/stops `tools/review_tool/app.py` (§2.7.3) as its own
  independently tracked subprocess — verified idempotent-start,
  data-dir-passthrough, and clean-stop (port fully released) via
  `/api/review/{status,start,stop}`.
- **2026-07-25 (major redesign)**: §2.7 (evidence & human review) rebuilt
  around **per-crossing prefilled review** instead of per-flag confirm/
  reject, after recognizing that only reviewing algorithmically-flagged
  events left every OTHER crossing's `direction`/`phone_flag`/`bike_type`
  entirely unreviewed — undermining §0.2's "every number must be
  defensible" requirement for the two-thirds-ish of the dataset that never
  got flagged in the first place. Concretely:
  - `review_queue.csv` and `vision/review_queue.py` (`ReviewQueueLogger`,
    `REVIEW_QUEUE_FIELDNAMES`, `REVIEW_STATUSES`) are **retired/deleted**.
    `events.csv` is now the only review artifact — every tripline-claimed
    crossing gets exactly one row, one evidence clip, and starts
    `review_status="pending"` (no more `"n/a"` unflagged case).
  - `vision/clips.py`: evidence clips are now keyed by `bike_id` **alone**
    (`bike_<id>.mp4`, not `bike_<id>_<flag_type>.mp4`) — one clip per
    crossing, generated for every claim regardless of whether anything
    was flagged.
  - `vision/config.py`: `CSV_FIELDNAMES` gained `reviewed_by`/
    `reviewed_at`; new `EVENT_REVIEW_STATUSES = ["pending", "reviewed"]`
    and `BIKE_TYPE_CLASSES` (shared taxonomy list, incl. `"unsure"`)
    replace the old `REVIEW_STATUSES`.
  - `tools/review_tool/app.py` rewritten: reads/writes `events.csv`
    directly (no second file); `/api/rows` defaults to `pending` only
    (`?all=1` to revisit); `/api/save` overwrites
    `direction`/`phone_flag`/`bike_type` in place with the reviewer's
    edits (or the algorithm's untouched prefill) and stamps
    `review_status="reviewed"` + `reviewed_by`/`reviewed_at`. UI (§2.7.3)
    now shows the algorithm's guess as editable controls with a
    single-keystroke "Confirm" fast path, not a blind confirm/reject
    choice.
  - §2.5.3's bike-type **labeling tool is folded into the review tool** —
    no separate `labels.csv`/labeling script; the review tool's
    `bike_type` correction on each reviewed row IS the label.
  - `python/tests/test_review_tool.py` added (pending-only filtering,
    show-all, confirm-unchanged, reviewer-correction, unknown-event-id
    404); `python/tests/test_clips.py` updated for the per-bike_id keying
    change. All 10 tests passing.
  - See §2.7, §2.5.3, and §3 for the updated target design/schema.
- **2026-07-25 (addition)**: Phase 8 (§2.8.2, live batch-run preview)
  built: `vision/preview.py`'s `write_preview_frame` (atomic JPEG
  overwrite, same temp-file+`os.replace` pattern as `checkpoint.py`)
  wired into `run_vision.py`'s main loop, plus a `--no-preview` flag; the
  run launcher (`tools/run_launcher/`) gained `/api/preview/status` +
  `/api/preview/image` read-only endpoints and a polling panel in
  `launcher.html`/`.js`/`.css` (progress bar + auto-refreshing `<img>`,
  falls back to the most-recently-modified preview JPEG so reloading the
  launcher page mid-run still finds it). `python/tests/test_preview.py`
  added (4 tests: decodable JPEG, scale downsizing, overwrite-in-place,
  empty-frame no-op). All 23 tests passing at the time.
- **2026-07-26 (addition)**: Phase 6 (§2.5.4, bike-type training dataset
  builder) started — first of that phase's four sub-pieces
  (dataset-builder → training script → inference integration →
  retraining loop, §2.5.4-§2.5.7). `python/vision/dataset.py` added: pure,
  fully-unit-tested planning logic (`read_reviewed_bike_type_rows`,
  `build_dataset_plan`, `next_version_dir`) plus one filesystem-touching
  step (`materialize_dataset`) that copies reviewed crops into
  `data/training/bike_type/v{N}/{train,val}/{class}/*.jpg`. Reads
  `events.csv`'s own `review_status=="reviewed"` rows directly — §2.5.4's
  original wording ("reads `labels.csv`") was corrected in place above,
  since that file no longer exists as of the 2026-07-25 review redesign
  (§2.5.3). New config constants: `BIKE_TYPE_TRAINING_DIR`,
  `BIKE_TYPE_TRAINABLE_CLASSES` (the 5 real classes, excluding the
  reviewer-only `"unsure"` answer), `BIKE_TYPE_MIN_IMAGES_PER_CLASS`
  (starting floor of 20, §7), `BIKE_TYPE_VAL_RATIO`,
  `BIKE_TYPE_SPLIT_SEED`. Thin CLI wrapper:
  `python/training/build_bike_type_dataset.py` (new `python/training/`
  directory for offline training scripts, alongside `python/vision/`'s
  pipeline code and `python/tools/`'s web apps). `python/tests/
  test_dataset.py` added (17 tests: row filtering, min-per-class
  guardrail reporting, stratified-split sizing/determinism,
  materialize-to-disk layout/non-destructiveness, version-dir
  incrementing). Smoke-tested end-to-end against the real (tiny)
  `data/output/events.csv`: correctly refuses to build a split at the
  default floor (`electric_citibike` has only 5 reviewed examples so
  far, every other class has zero) and correctly builds+copies a real
  4-train/1-val split when the floor is manually lowered for the test.
  All 42 tests passing. Training script (§2.5.5) and inference
  integration (§2.5.6) are the next slices — not yet started.
- **2026-07-26 (usability pass)**: Review tool (§2.7.3) UI overhauled to
  cut clicks/mouse dependence out of the per-crossing review loop, ahead
  of resuming Phase 6 training work — reviewing more crossings faster is
  what actually unblocks that phase (Phase 6 needs far more reviewed
  labels than exist today, §8's prior entry). Changes:
  - `direction`/`phone_flag`/`bike_type` are now **clickable button
    groups** (one button per option) instead of a dropdown/checkbox/
    dropdown — setting any field is always exactly one click. Every
    option shows a single-key hotkey badge (`q`/`w`/`e` for direction,
    `z`/`x` for phone_flag, `1`-`7` for bike_type) and is listed in an
    on-page collapsible "Keyboard shortcuts" legend, so a reviewer who's
    learned the layout never needs the mouse. Selected buttons are
    color-coded by semantic tone (green=good, red=bad, blue=info,
    grey=neutral) for at-a-glance state.
  - Added a **full-resolution still-crop thumbnail** next to the evidence
    clip (new `GET /api/crop`, mirrors `/api/clip`'s by-event_id-lookup +
    repo-root-containment pattern) — the clip is downscaled ~0.5x for
    encoding efficiency, the still is sharper for judging `bike_type`.
  - Added **"Undo last confirm" (`u` key + button)**, backed by a new
    `POST /api/unreview` endpoint that reverts one row's `review_status`
    back to `"pending"` and clears `reviewed_by`/`reviewed_at` — a
    fat-fingered Confirm no longer requires switching to "Show all" and
    hunting for the row by hand.
  - `python/tests/test_review_tool.py` gained 5 new tests covering
    `/api/crop` (happy path + missing-crop_path + unknown-event_id) and
    `/api/unreview` (reverts correctly + unknown-event_id). All 47 tests
    passing.
  - Caught and fixed during manual smoke-testing: an `/api/unreview` call
    against the real `data/output/events.csv` (rather than a test
    fixture) transiently reverted one already-reviewed real row back to
    `"pending"` — restored by hand immediately after. A reminder that
    this endpoint, like `/api/save`, writes directly to whatever
    `--data-dir` it's pointed at; smoke tests going forward should use a
    scratch copy of `events.csv`, not the live one, when exercising
    review-tool endpoints that mutate review_status.
- **2026-07-26 (addition)**: Phase 6 (§2.5.5, bike-type training script) —
  second of that phase's four sub-pieces, landed on top of §2.5.4's
  dataset builder. `python/vision/bike_type_training.py` added: pure/
  injectable logic (`build_train_kwargs`, `iter_val_images`/
  `class_from_val_path`, `collect_predictions`, `compute_classification_
  metrics`, `write_metrics_json`) with zero `ultralytics` import, so the
  entire metrics pipeline is testable against a fake predictor — no real
  model/GPU needed. Thin CLI: `python/training/train_bike_type.py`
  (mirrors `build_bike_type_dataset.py`'s shape: defaults to the most
  recent dataset version via a new `vision.dataset.latest_version_dir`
  — the read-side counterpart to `next_version_dir`, which itself gained
  an optional `prefix=` param so both dataset splits
  (`data/training/bike_type/v{N}`) and trained models
  (`data/models/bike_type_classifier_v{N}`) can share one version-
  numbering helper without colliding). New config constants:
  `BIKE_TYPE_MODELS_DIR`, `BIKE_TYPE_MODEL_PREFIX`,
  `BIKE_TYPE_CLASSIFIER_BASE_WEIGHTS` (`models/yolo11n-cls.pt`),
  `BIKE_TYPE_TRAIN_EPOCHS` (30), `BIKE_TYPE_TRAIN_IMGSZ` (224),
  `BIKE_TYPE_TRAIN_SEED` (42). `python/tests/test_bike_type_training.py`
  added (14 tests) plus 6 new `next_version_dir`/`latest_version_dir`
  prefix-support tests in `test_dataset.py`. All 63 tests passing.
  Smoke-tested end-to-end with a fabricated 2-class/16-image dataset (1
  epoch, imgsz=32): confirmed `--dry-run` reports the right dataset/
  weights/target-dir/kwargs without importing ultralytics; confirmed a
  real run trains via `ultralytics`, copies `weights/best.pt` to this
  version's `weights.pt`, re-predicts over the val split with the
  trained model, and writes a correct `metrics.json` (right per-class
  precision/recall/F1/support and confusion matrix) — fabricated dataset
  and model dir deleted afterward, nothing left behind. Deliberately does
  NOT implement §6.2's promotion rule (comparing a new version against
  the previous one) — there's only one real trained version so far, so
  that comparison has nothing to compare against yet; noted in §2.5.5 as
  the next slice once that's no longer true. Inference integration
  (§2.5.6) is the next sub-piece after that.
- **2026-07-26 (addition)**: Batch-run launcher (§2.8.3) gained a
  **multi-video queue** — the single-video `--input` dropdown became a
  checkbox list (any number of videos tickable at once, plus "All" /
  "None" / "to_process/ only" toolbar buttons), and hitting Run with N
  videos checked now queues N jobs instead of requiring N separate manual
  Run clicks. Backend (`tools/run_launcher/app.py`): `/api/run` now takes
  a `jobs` list (`[{label, argv}, ...]`) instead of a single `argv`;
  still only one `run_vision.py` subprocess alive at a time (sequential,
  never parallel, matching the "one local GPU/MPS device" constraint that
  motivated the original single-run-at-a-time design, §2.8.3) — the
  backend's `_stream()` generator walks the job list itself, printing a
  `===== [i/N] label =====` header before each job's own piped
  stdout/stderr so the log panel reads like N terminal sessions back to
  back, and updating `_last_data_dir`/`_last_video_stem` (the "Review
  crossings" button + live-preview panel's pointers, §2.7.3/§2.8.2) as
  each job starts, not just once per `/api/run` call. `/api/status`
  gained a `jobs: [{label, status}]` field (`pending`/`running`/`done`/
  `error`/`stopped`) read by a new queue panel in the UI, independent of
  the log text. `/api/stop` now also marks every still-`pending` job in
  the current queue `stopped`, so Stop drains the whole queue rather than
  continuing on to the next video — there's no "skip just this one"
  control. This is a straight reversal of §2.8.3's original "still
  explicitly out of scope: multi-job queuing/scheduling" line (kept
  in place there, not deleted, with a note pointing here) — running
  multiple jobs CONCURRENTLY is still out of scope; only sequential
  queuing changed. `python/tests/test_run_launcher.py` added (8 tests,
  using a tiny fake stand-in script instead of real `run_vision.py` so
  they run in ~1s with no model/video dependency): jobs validation,
  single-job run, strict in-order sequential multi-job execution
  (verified via string-index ordering in the streamed output, not just
  final status), default label fallback to the `--input` path, a failing
  job reporting `status="error"` without crashing the rest of the queue,
  the existing `409` already-running lock, and `/api/stop` marking
  pending jobs `stopped`. All 71 tests passing. Smoke-tested manually via
  `app.test_client()` with two real queued fake jobs end-to-end (see
  test file for the same scenario as an automated regression).
- **2026-07-27 (addition)**: First **real** Phase 6 bike-type training run
  (§2.5.4, §2.5.5), now that review (§2.7) has accumulated enough labeled
  data — previously only smoke-tested against fabricated datasets.
  Confirmed training is **CLI-only** — deliberately not wired into any of
  the three web UIs (§2.8); the run launcher (§2.8.3) only introspects
  `run_vision.py`'s own parser and has no knowledge of the training
  scripts, so "run a training" today means invoking
  `build_bike_type_dataset.py` then `train_bike_type.py` directly from a
  terminal. Revisit as a possible launcher addition later if that proves
  annoying at real volume — not scoped now.
  - Source data: all 573 crossings in `data/output/events.csv` are
    `review_status=="reviewed"`.
  - `build_bike_type_dataset.py` correctly excluded `scooter` (4 reviewed
    images, below the 20-image floor, §7) and built
    `data/training/bike_type/v1/` as a real **4-class** split:
    `electric_citibike` (208 train / 52 val), `other_ebike` (99/25),
    `regular_citibike` (46/11), `other_road_bike` (31/8) — 384 train / 96
    val images total.
  - `train_bike_type.py` fine-tuned `yolo11n-cls.pt` for 30 epochs
    (imgsz=224) in ~5 minutes (this particular ultralytics/torch build ran
    on CPU rather than MPS on this machine — worth revisiting). Wrote
    `data/models/bike_type_classifier_v1/` (`weights.pt`, `metrics.json`).
  - **Result: 98.96% overall val accuracy (96 images).** Per-class:
    `electric_citibike` P=1.00/R=1.00 (n=52), `regular_citibike`
    P=1.00/R=1.00 (n=11), `other_ebike` P=0.96/R=1.00 (n=25),
    `other_road_bike` P=1.00/R=0.88 (n=8). Confusion matrix shows exactly
    one error in the whole val set: one `other_road_bike` predicted as
    `other_ebike`. All 4 trainable classes are comfortably usable; no
    class looks like it's masking a failure the way §6.2 warns aggregate
    accuracy can.
  - **Not yet done** (next slices, still open): §2.5.6 inference
    integration (wiring `bike_type_classifier_v1` into the pipeline to
    populate `bike_type`/`bike_type_source` on future runs — this v1 is
    trained but not yet consumed anywhere), and §6.2's promotion rule
    (nothing to compare v1 against yet, as noted in §2.5.5). Scooter
    remains blocked on more reviewed volume, §7.
  - Confirmed **phone-use (§2.4, Phase 7) is a fully separate,
    not-yet-built pipeline** — no training script exists for it yet (only
    `build_bike_type_dataset.py`/`train_bike_type.py` exist under
    `python/training/`). Reviewed `phone_flag` labels do already exist
    (505 False / 68 True across the same 573 reviewed rows) — enough to
    attempt a v1, though thin/imbalanced on the positive class — but
    building that pipeline is unstarted, greenfield work, not a "just run
    it" step like bike-type was. Left as a separate follow-on task.
- **2026-07-29 (small UI fix)**: `vision/overlay.py`'s `draw_hud_counters`
  (the top-left "Confirmed Riders" / "Wrong Way Riders" / "Phone Users"
  running totals, drawn every frame throughout a batch run) standardized —
  previously each of the three lines had its own font scale (1/1/1.4),
  thickness (2/2/3), and vertical spacing, and used three clashing
  primary colors (cyan/orange/red) with no outline. Now all three share
  one scale/thickness/line-height (`_HUD_SCALE`/`_HUD_THICKNESS`/
  `_HUD_LINE_HEIGHT` constants at the top of the function) and a
  harmonious white/gold/coral palette, each drawn with a black outline
  pass first for legibility over bright/busy footage — purely cosmetic,
  no behavior change. Not covered by an existing test (no test asserted
  on the old text/colors/positions); verified visually by rendering the
  function onto a blank frame and inspecting the output image. All 121
  tests still passing.
- **2026-07-29 (redesign)**: §2.4 (phone-use detection) redesigned around
  a trained image classifier over multiple frames of each crossing's
  evidence clip (§2.7.1). New design, training pipeline, launcher wiring,
  and schema (`phone_flag_prob`/`phone_flag_source`) described in §2.4,
  §2.4.1, §2.8.3, §2.8.4, §3, §6.1. Implementation (dataset builder,
  training script, inference wiring, launcher button, review-tool
  confusion matrix) is Phase 7 work, tracked here as it lands.
- **2026-07-29 (Phase 7, review-tool slice — landed)**: phone-evidence
  marking is now **active**, not passive. §2.4.1's positives bullet
  originally had the review tool capture whatever playback timestamp the
  autoplaying, looping evidence clip happened to be showing at Confirm —
  attractive because it cost the reviewer nothing, but the frame it lands
  on is essentially arbitrary, which makes it worthless as the anchor a
  training window gets centered on. Replaced with a deliberate
  **"Mark phone moment"** action (`m`, or a button): the reviewer scrubs
  to the frame where the phone use is clearest and marks it, and *that*
  timestamp is stored in `phone_evidence_times`. To make scrubbing possible
  the evidence clip gained native `<video>` controls plus keyboard
  equivalents (`space` play/pause, `,`/`.` frame step). Confirming a
  `phone_flag=True` row with nothing marked is refused both client-side
  and in `POST /api/save` (400), so no positive can land without an
  anchor; the sole exception is a row whose clip won't play, which saves
  with a blank anchor rather than trapping the reviewer.
  Rejected **time ranges** in favor of point marks — the dataset builder
  already expands a configurable window around each anchor, so a dragged
  range would largely duplicate that while costing a drag interaction;
  noted in §2.4.1. **Several marks per crossing** ARE supported (shift+`M`
  clears them all), because one crossing can show phone use at several
  genuinely different-looking moments and each is real pose diversity;
  marks within one window of each other are collapsed, and the count is
  capped (`PHONE_EVIDENCE_MAX_MARKS`) so a single enthusiastically-marked
  crossing can't dominate the rare positive class. That made the column
  a `;`-separated list and so **renamed `phone_evidence_time` →
  `phone_evidence_times`** — done now precisely because the column was
  still empty; a column named singular while holding three values is the
  kind of quiet lie that costs someone an afternoon later. Two new
  constants: `PHONE_EVIDENCE_WINDOW_SEC` (the builder's per-anchor sampling
  width, which also defines "too close to be a distinct mark") and
  `PHONE_EVIDENCE_MAX_MARKS`, both served to the UI via `/api/meta` so the
  client's feedback can't drift from what `api_save` enforces. The column
  is written only by `api_save` — which sorts/dedupes/caps rather than
  trusting the client — and deliberately kept OUT of
  `EVENT_EDITABLE_FIELDS` (no algorithm prefill exists for a human to
  correct, and its value is conditional on `phone_flag`), documented at
  both `config.py` and `app.py`. Also recorded a **grouped-split
  requirement** on the not-yet-built dataset builder (§2.4.1,
  `PHONE_VAL_RATIO`'s comment): frames must be split by `event_id`, never
  frame-wise, or near-duplicate frames of one rider leak across train/val
  and the val precision/recall §6.2's promotion gate depends on becomes
  fiction. Wording updated in §2.4, §2.4.1, §2.7.3, §3. Also while in §3:
  added the missing `clip_path` row, which had been absent from the table
  since the 2026-07-25 redesign despite being in `CSV_FIELDNAMES`. Tests in
  `python/tests/test_review_tool.py` cover marks persisting, sorting,
  dedup, the cap, bare-scalar acceptance, False blanking the column,
  unmarked-True rejection, the unplayable-clip escape hatch, an omitted
  field keeping existing marks, and non-numeric/negative rejection
  (including one bad element in an otherwise-valid list).
  `data/output/events.csv` was migrated twice in the process — first to the
  current header (it still had the pre-Phase-7 17-column one, which would
  have misaligned any appended row), then for the singular→plural rename.
  **Still open** for Phase 7: removing the old heuristic (§2.4's previous
  design), the new dataset builder/training script, inference wiring, and
  the launcher's "Retrain phone model" button (§2.8.4).
- **2026-07-29 (Phase 7, heuristic removal — landed)**: the entire
  pose-geometry phone-detection heuristic is **deleted**, not deprecated.
  Gone: `vision/phone_signals.py` (740 lines — the five-tier
  CALL/VIEW/ASYMMETRY/GENERAL/OBJECT persistence machine),
  `vision/phone_features.py` + the `phone_features.csv` sidecar it wrote,
  the old `vision/phone_dataset.py` (the tuning-harness join layer — which
  also frees that filename for §2.4.1's actual dataset builder, a name
  collision worth noting),  `training/tune_phone_detection.py`,
  `tools/phone_tuner/` and its launcher **"Improve phone detection"**
  button + `/api/tuner/*` + `/api/tune_phone_detection` routes, ~120 lines
  of hand-tuned `config.py` thresholds, `overlay.py`'s pose skeleton /
  SEALED BY tally / LIVE SIGNALS spreadsheet / live-thresholds panel
  (520 → 169 lines; `draw_debug_panel` collapsed back to
  `draw_hud_panel`), the `--phone-debug` and `--no-phone-features` CLI
  flags, and ~970 lines of tests for all of it.
  **Two models became one.** The pose model existed solely to feed this
  heuristic, and the heuristic ran a further phone-object probe on a rider
  crop — so `run_vision.py`'s per-frame loop was doing up to three model
  inferences per rider per frame. It now does one. The person↔bike IoU
  match and green rider box went with it (evidence crops/clips come from
  the BIKE box history, so nothing else consumed person boxes), taking
  `RIDER_MATCH_MIN_IOU` and `POSE_MODEL_WEIGHTS` with them; the diagnosis
  behind that IoU-not-IoA choice is preserved as a comment in `config.py`
  in case rider matching is ever needed again. Persons are still detected
  (same single `predict()` call, no extra cost).
  `events.py`'s `flag_phone_usage` is deliberately KEPT though currently
  uncalled: the trained classifier runs at clip-finalize time, i.e. after
  the row is on disk, so it will set `phone_flag` through that same
  dirty-row reconciliation path — which is also why `phone_flag` stays in
  `EVENT_RECONCILABLE_FIELDS`. Until that lands, this pipeline leaves
  `phone_flag` False and the HUD's "Phone Users" counter reads 0; the
  reviewer's value (§2.7.3) is the only source of truth in the meantime.
  **Two pre-existing breakages surfaced and were fixed**, both from
  `d32e44c`, both unrelated to this slice but on the lines it touched:
  `run_vision.py` referenced `config.POSE_MODEL_WEIGHTS_V2` and
  `config.DETECTION_MODEL_WEIGHTS_V2`, neither of which was ever defined,
  and `config.LINE_ZONE_MIN_CROSSING_THRESHOLD` had been deleted while
  `triplines.py` still read it. `run_vision.py` therefore could not start
  at all — it raised `AttributeError` before the first frame. The pose
  reference went away with the pose model; the detection one now points at
  the constant that exists (`DETECTION_MODEL_WEIGHTS`, `yolov8m.pt` — a
  naming repair, NOT a model change: whether to move to the `yolo11m.pt`
  sitting in `models/` is a real detector swap that shifts every tuned
  threshold and needs its own A/B, §5.2); the LineZone constant was
  restored at its original value of 1 from git. Verified by an actual
  264-frame run: 4 crossings logged, 2 wrong-way, 0 phone users,
  `bike_type` still prefilled by `bike_type_classifier_v2` (the
  custom-trained classifiers are untouched by any of this — they live under
  `data/models/` and are located by prefix, entirely separate from the
  off-the-shelf detector weights). 108 tests passing.
- **2026-07-29 (Phase 7, dataset builder — landed)**: §2.4.1's frame
  sampler exists. `vision/phone_dataset.py` reads reviewer-confirmed rows
  out of `events.csv`, expands each `phone_evidence_times` mark into a
  `PHONE_EVIDENCE_WINDOW_SEC` window, free-samples negatives across the
  whole clip, quality-gates candidates by variance-of-Laplacian, and
  writes `data/training/phone_use/v{N}/{train,val}/{true,false}/*.jpg`;
  `training/build_phone_dataset.py` is the CLI (`--dry-run` returns before
  anything decodes video or creates a directory). 24 tests.
  The **filename collision noted in the previous entry is resolved**: the
  old `vision/phone_dataset.py` was the heuristic tuning-harness join
  layer, and deleting it freed the path §2.4.1 always wanted for the real
  builder.
  Three properties are load-bearing rather than incidental, and each has a
  test naming it: the split is grouped by `event_id` (no crossing's frames
  appear on both sides — `test_split_is_grouped_by_crossing`); the quality
  gate is comparative *then* absolute, so a window of pure motion blur
  contributes nothing rather than its least-bad smear; and the
  negative:positive cap drops whole negative **crossings**, never part of
  one, because subsampling within a crossing would re-break the grouping.
  Also documented in §2.4.1: **marking writes no images.** A mark is a
  number in a CSV cell; every frame is extracted later by
  `materialize_dataset`. So a mis-mark is a CSV edit rather than an
  orphaned file, and re-tuning any sampling knob rebuilds the entire
  dataset as a fresh `v{N}` from the same marks with zero re-reviewing.
  No cropping is applied on extraction either — clips are already bike-box
  crops (§2.7.1), so a clip frame *is* a rider crop.
  **Real-data state at landing**: of 44 reviewer-confirmed `phone_flag=True`
  crossings, only 4 carry marks — the rest were reviewed before the marking
  control existed, so the builder counts them `positive_without_marks` and
  they contribute no frames. 4 against a floor of
  `PHONE_MIN_POSITIVE_EXAMPLES=20` blocks a build, which is the intended
  behavior, not a bug: those videos need re-reviewing before there's a v1
  dataset.
- **2026-07-29 (Phase 7, training script — landed)**: §2.4.1's trainer
  exists. `vision/phone_use_training.py` + `training/train_phone_use.py`
  fine-tune `PHONE_CLASSIFIER_BASE_WEIGHTS` (the same YOLO11n-cls backbone
  bike-type uses) into `data/models/phone_classifier_v{N}/` — `weights.pt`,
  `metrics.json`, and the `dataset/` tree it actually trained on. 25 tests.
  Two decisions here were forced by facts rather than chosen:
  **Rebalancing is oversampling because class weights don't exist.**
  §2.4.1 allowed "class weighting or oversampling"; checking ultralytics
  8.4.102 settled it — `v8ClassificationLoss` is a bare
  `F.cross_entropy(..., reduction="mean")` with no `weight=` argument, so
  there is no per-class weight for `train()` to accept. The script stages
  `phone_classifier_v{N}/dataset/` as symlinks back into the dataset
  version, repeating minority-class links up to
  `PHONE_TRAIN_TARGET_CLASS_RATIO` and capping per-frame repeats at
  `PHONE_TRAIN_MAX_OVERSAMPLE_FACTOR` (falling short of the target and
  *saying so* beats hitting it by 30x-duplicating six images). Staging
  rather than editing `v{N}/` keeps the dataset an immutable artifact and
  records exactly what a model saw next to its weights, for ~0 disk.
  `val/` is linked through un-oversampled — duplicating val frames would
  inflate the rare class's support and flatter the precision §6.2's gate
  reads.
  **Evaluation thresholds the positive probability instead of taking
  argmax**, because §2.4 asks for a precision-oriented operating point and
  argmax optimizes accuracy. `metrics.json` therefore records the
  `threshold` used plus a `threshold_sweep` over
  `PHONE_THRESHOLD_SWEEP` — free, since every val probability is already
  computed, and it makes `PHONE_DECISION_THRESHOLD` (0.7 for now) a number
  read off real val performance rather than picked a priori. §6.2's gate
  must compare two versions at the *same* threshold; recording it is what
  makes that checkable at all.
  **Shared scaffolding extracted, not duplicated**: `build_train_kwargs`,
  `iter_val_images`, `class_from_val_path`, and `collect_predictions` were
  never bike-type-specific (they take a `classes` list and read a layout
  both builders write), so they moved to
  `vision/classification_training.py` — the same extraction, for the same
  reason, as `vision/classification_metrics.py` on 2026-07-28.
  `vision/bike_type_training.py` is now purely re-exports, so every
  existing import of those six names is unchanged.
  Verified by a real 2-epoch run on synthetic images in `/tmp`: ultralytics
  read 85 staged train images (40 negatives + 45 oversampled positives from
  9 originals) and 13 un-oversampled val images, wrote `weights.pt` and a
  `metrics.json` carrying its threshold, sweep, and oversampling
  provenance — and the source dataset version still held its original 9
  positives afterward. 157 tests passing.
- **2026-07-29 (Phase 7, inference wiring — landed)**: `phone_flag` is a
  model output again. `vision/phone_classifier.py` loads the latest
  `phone_classifier_v{N}`, samples `PHONE_INFERENCE_FRAMES_PER_CLIP` frames
  across a finished evidence clip, aggregates them to one probability, and
  compares it against `PHONE_DECISION_THRESHOLD`. 19 tests, plus 6 in
  `test_events.py` for the wiring.
  **It runs from `attach_clip`, not from finalize** — the structural
  difference from bike-type (§2.5.6), which classifies the single crop
  already in memory when the row is written. Judging phone use needs the
  CLIP, whose capture window always outlasts the crop-frame-selection
  window that finalizes the row, so the prediction arrives afterward and
  lands on disk through `apply_phone_prediction` -> `reconcile_dirty_rows`.
  `phone_flag_prob`/`phone_flag_source` therefore joined
  `EVENT_RECONCILABLE_FIELDS`: they have to travel WITH the flag, or a
  True lands on disk with a blank probability and no record of which
  version produced it. `flag_phone_usage` was replaced by
  `apply_phone_prediction` — the old method existed for the pose
  heuristic's per-frame loop and could only ever assert "phone seen",
  with no probability and no way to express a confident negative.
  **The aggregate is the K-th highest frame probability**, not the mean or
  the max, and neither of those is a near-miss. The MEAN dilutes true
  positives: phone use is momentary, so a real one may be clear in 2 of 8
  frames, and averaging in six frames of nothing sinks it below any useful
  threshold. The MAX lets one spuriously confident frame flag a whole
  crossing, which is the precision loss §2.4 exists to prevent. K=2 takes
  a momentary behavior seriously while requiring corroboration. Both
  failure modes have a test named after them.
  **A declined judgment is `None`, never `False`.** `phone_flag` is
  already False in a fresh row, so a classifier returning False on failure
  would be indistinguishable from one making real negative predictions,
  and a broken model could write confident-looking negatives across a
  whole run unnoticed. `predict_clip` returns `(None, "", "")` for every
  failure — unloadable model, corrupt clip, all frames unreadable — and
  `apply_phone_prediction` treats it as a no-op. A populated
  `phone_flag_source` is thus the signal that a model genuinely looked
  (§6.1); a blank one means nothing did.
  Two smaller consequences: the HUD's phone counter is now incremented
  from the clip-drain path, because a flag arrives seconds after the
  crossing by which time the bike has usually left frame and the per-frame
  check would silently undercount; and `--no-phone-classify` /
  `--phone-weights` mirror the bike-type flags.
  Verified against real footage: a throwaway 2-epoch model was trained on
  synthetic frames and pointed at a 25-second slice with `--phone-weights`.
  All 6 crossings came back with a probability and
  `phone_flag_source=model:phone_classifier_v1`, one crossed the 0.7
  threshold, the HUD's count matched it, and `bike_type` still prefilled
  from `bike_type_classifier_v2` alongside. (The probabilities themselves
  were meaningless — that model was trained on white rectangles — the
  plumbing was what was under test.)
- **2026-07-29 (Phase 7, launcher button — landed)**: `/api/train_phone_use`
  and the "Retrain phone model" widget, exactly as §2.8.3/§2.8.4 already
  specified. 4 tests.
  Both retrain endpoints now share `_queue_retrain_chain` +
  `_stream_retrain_chain` instead of each carrying its own copy of the
  ~70-line subprocess/stop/abort loop — none of that machinery was ever
  specific to which classifier was being trained, and two copies would
  have had to stay in sync forever. The single shared run slot still means
  a batch run and either retrain are mutually exclusive (409), and Stop
  and the queue panel work on all three unchanged; `setBusy` now disables
  the new button too, since every button that can claim that slot must be,
  or the UI offers an action the server can only refuse.
  This closes the loop the 2026-07-29 heuristic-removal entry left open:
  the "Improve phone detection" button is gone and its replacement exists.
  The difference is the point of the §2.4 redesign — improving phone
  detection is now "review more crossings, hit Retrain", judged on a
  held-out split, rather than a human sweeping thresholds against the same
  data they were fitted to.
  **Phase 7 is code-complete.** What remains is data, not code: the
  builder needs `PHONE_MIN_POSITIVE_EXAMPLES` reviewed positives carrying
  marks, and only 4 do. Until then every piece runs and reports honestly
  that there's nothing to train on yet.
- **2026-07-29 (§6.2 promotion gate + §5.3 reviewed-slice check — landed)**:
  the two cross-cutting rules that were specified but never implemented.
  47 new tests (233 total).
  **§6.2 was not just missing, it was actively wrong by default.** Both
  classifiers loaded the highest `v{N}`, so a retrain that regressed a
  class's recall silently became production for having a bigger number, and
  the `metrics.json` files sat unread. `vision/promotion.py` +
  `training/promote_model.py` implement the rule; a `promoted.json` marker in
  a version's own directory (containing the verdict that promoted it) is what
  `production_version_dir` — and therefore both inference wrappers — now
  resolve against.
  **The implementation is deliberately not "diff two metrics.json files."**
  That reading looks obvious and is biased toward promoting: each version's
  metrics come from its own dataset version's split, and the candidate's is
  newer, larger, and usually easier. §6.2's "on the same held-out validation
  split used by the previous version" requires re-evaluating the PREVIOUS
  model on the CANDIDATE's split, which is what the CLI does. Its known
  limitation is documented and points the safe way: the candidate's val split
  may hold images the incumbent trained on, so the incumbent flatters itself
  and the gate is conservative rather than permissive.
  Migration was designed so this couldn't un-deploy anything: an un-gated
  models dir still falls back to highest-`v{N}`, so `bike_type_classifier_v2`
  kept serving on the day this landed. Running the gate once is what opts a
  model in.
  Verified on the real bike-type models — v1 vs v2 over 96 real val images,
  both re-evaluated on the same split. **v2 turns out to be identical to v1
  on every class, every delta +0.000.** It would pass the gate, but it is not
  an improvement, and nothing before today would have told us that.
  **§5.3 needed a schema change before it could be computed at all**, which
  is the more interesting finding. The review tool writes the reviewer's
  value into the same column as the prefill, so the algorithm's guess was
  destroyed the instant a human touched the row — across all 268 reviewed
  rows at the time of writing. "Compare the prefilled guess against the
  reviewer's final value" had no guess left to read. §3 gains
  `bike_type_pred`/`phone_flag_pred`: write-once by the pipeline, in no
  ownership list precisely so the review tool cannot overwrite the thing they
  exist to preserve. `phone_flag_pred` is blank rather than `False` when no
  model judged the crossing, for the same reason `phone_flag_source` is —
  an absent prediction must not read as a confident negative.
  `vision/reviewed_accuracy.py` + `training/evaluate_reviewed_slice.py`
  report it, leading with COVERAGE rather than percentages, because rows
  reviewed before those columns existed can never contribute. Current
  coverage is honestly 0 of 164; it populates from here on.
  **A near-miss worth recording.** Migrating `events.csv` to the new columns
  while a `run_vision.py` was live would have corrupted it: that process held
  the old 20-column `CSV_FIELDNAMES` in memory, so its appends would have
  misaligned every field after the insertion point, and its end-of-run
  `reconcile_dirty_rows` would have raised on the unexpected columns after
  hours of work. Caught before damage and reverted. The structural fix is
  `csv_io.ensure_fieldnames`, called from `EventLogger.__init__`: it upgrades
  a stale header atomically (adding missing columns, dropping only EMPTY
  retired ones, raising `SchemaConflict` on a populated unknown column) and
  compares the full ORDERED list, since a reordered header misaligns rows
  exactly as badly as a missing one. This project had already paid for a
  hand-run migration twice (17->20, 20->22 columns); schema drift is now the
  code's problem rather than something a human has to remember before the
  next run.





- **2026-07-30 (presentation pass across all three local tools — landed)**:
  no pipeline behaviour changed; this entry exists because the reasoning
  behind a look is the part that gets lost, and because two of the changes
  are load-bearing rather than cosmetic. 24 new tests (280 total).
  **The launcher's left column was reordered to match how it's used**:
  video picker → Advanced settings → Run/Stop → status+queue → review →
  Retrain models. It had review *above* the queue and the retrain buttons up
  in the header, which is roughly backwards — reviewing is what you do once a
  run has FINISHED, and retraining once review has accumulated labels. Two
  structural consequences: the idle/running banner became the queue panel's
  header instead of a second element describing the same state from the other
  end of the column, and every flag except the video picker moved into the
  Advanced drawer via an allowlist (`PRIMARY_DESTS`) rather than a per-field
  `advanced: true`. That flag had accumulated the wrong default — each new
  `run_vision.py` flag arrived unmarked and therefore landed on the main
  screen, which is how the everyday form grew to a dozen controls a normal run
  never touches. An allowlist puts new flags in the drawer unless someone
  decides otherwise.
  **Two status texts became labels on the controls they described.** The
  review tool's "running / not running" line spent a whole row on the TOOL
  when the useful fact is how much work is waiting, so the pending count moved
  onto the button ("142 crossings to review") and the line went away —
  `vision.events.count_pending_reviews` computes it launcher-side, sharing
  `is_pending` with the review tool so the two can't disagree, and returning
  `None` rather than `0` for a missing events.csv so "nothing processed yet"
  and "all reviewed" get different words. Likewise the Run button says "Select
  at least one video" instead of a disabled button plus an error line reading
  `Missing required: --input`, which named a flag the form doesn't even show.
  A disabled control and a separate explanation make you look in two places to
  learn one thing.
  **Type: one shared vocabulary, seven roles, in `tools/_shared/static/`.**
  The three tools had accumulated roughly a dozen ad-hoc size/weight pairs
  between them, and "13px" meant different things in each. IBM Plex Sans +
  Mono (one superfamily, so they share a skeleton and vertical metrics) are
  vendored — not CDN-linked, since these tools have to work offline, where a
  Google Fonts `<link>` silently falls back while adding blocking requests.
  The mono/sans split carries meaning rather than decoration: **sans is what
  the interface says, mono is what the system says or what you typed as data**
  — paths, filenames, identifiers, counts, run state, CSV values. In tools
  whose whole job is shuttling CSV rows and file paths around, that does real
  work. Tokens and fonts are shared; which selector takes which role stays
  local to each tool, because the selectors are local and colour is not part
  of a role. `tests/test_tool_typography.py` checks the parts that fail
  silently: every `font-size`/`font-family` goes through a token, every weight
  a role asks for has a real `@font-face` and a real file (with only a 400
  face the browser synthesises bolder weights by smearing the stems, which on
  a monospace face is glaring — this actually happened), and every template
  links the shared sheet BEFORE its own.
  **The burned-in video overlay took the same typeface** (`vision/overlay.py`
  now renders IBM Plex Mono through Pillow onto the BGR frame, ROI-limited,
  `anchor="ls"` to match cv2's baseline origin). Labels became white text on a
  filled chip rather than outlined text: an outline fights whatever is behind
  it and goes muddy over busy footage, while a chip brings its own background
  and reads at any size. Bike ID, wrong-way and phone stack as chips above the
  box, ID innermost. `draw_alert_banner`'s `anchor_y` now bounds the whole
  banner rather than just the text baseline — it used to overlap the ID tag,
  since both anchored a few px above the box top.
  **That work turned out to make the overlay faster, for a reason unrelated to
  type.** `_draw_panel` was copying the entire frame, drawing a rectangle on
  the copy, and `addWeighted`-ing two full frames together — 8.3M pixels of
  work at 4K to tint a ~940×290 panel, and outside the rectangle it was
  blending the frame with an identical copy of itself, computing nothing. It
  now blends only the panel's own ROI: 5.2ms → 1.7ms. Measured head-to-head at
  4K with 10 bikes on screen, the overlay went from **4.85ms/frame to
  2.70ms/frame** — 1.8× faster than before the typeface work, because that fix
  saved more than Pillow's per-glyph rendering costs. At the observed ~5.5fps
  (~182ms/frame) the overlay is 1.5% of the frame budget. Per-bike chip cost
  is ~0.1ms and scales linearly. Two tests pin the panel down, including that
  it tints exactly its requested rectangle — the old `cv2.rectangle(
  thickness=-1)` fill is inclusive of both corners, so a 400×200 request drew
  401×201.
  **The tripwire editor (§2.8.1) joined all of this**, having been a
  light-theme one-off with its own font stack and its own six ad-hoc sizes.
  That was fine while it was something you started by hand in its own tab and
  stopped being fine once the launcher grew a button that opens it: two windows
  of the same toolchain, one dark and one light, read as two unrelated
  programs. It also gained `--port` and `use_reloader=False`, both required by
  being a tracked subprocess — Werkzeug's reloader forks on startup, which
  would orphan the handle the launcher holds, so terminating the parent would
  leave the real server running.
  **Renamed "Tripline profile editor" → "Tripwire editor", UI only.**
  "Tripwire" is what the pipeline that CONSUMES these files calls the lines
  (`vision/triplines.py`'s own docstring describes "a list of ANY number of
  tripwires") and is the more common word in the codebase, so the tool that
  authors them shouldn't be the one place saying "tripline". The directory,
  the module names, the config constants and the profile JSON's `lines` key
  are all untouched: a half-done identifier sweep is worse drift than a
  consistent UI over mixed internals, and nothing that reads or writes a
  profile changed. A full sweep across the ~19 files carrying either word is
  still available and still unrequested.
  **`_ManagedTool` replaced the launcher's per-tool globals.** Both helper
  tools (review, editor) were going to need the same lock/proc/port triplet
  plus the same start/stop/cleanup functions, and the interesting parts —
  fresh ephemeral port per launch, atexit *and* signal cleanup — are exactly
  the parts that matter: a fixed port plus a detached child is what used to let
  a stale orphan get mistaken for a live server. Copied, that'd be two places
  to keep right. A third helper tool now needs one more instance and nothing
  else. Tested against a stand-in that binds a socket and sleeps, so the
  lifecycle is covered without a Flask app: the child is told which port, a
  second start reuses the running server rather than spawning a rival, a stop
  actually releases the port, and a child that dies instead of binding
  surfaces as an error rather than as a URL the browser then fails to open.

- **2026-07-30 (review tool glanceability — landed)**: every `bike_type`
  option gained a colour, and the current selections are now mirrored onto the
  clip itself as a live readout. 6 new tests (286 total). No schema or
  pipeline change.
  **Both follow from the hotkeys.** Every option has one (q/w/e, z/x, 1-7), so
  a practised reviewer sets these fields without looking at them — which means
  the controls spend their time being READ ("what is this row currently set
  to?") rather than pressed, and reading them meant looking away from the rider
  and back, several hundred times a session.
  **The two Citi Bike blues are measured, not picked.** Sampling the
  strongly-coloured pixels (S>110, V 70-245) of the reviewed crops for each
  class — 24 regular, 60 electric — gives a dominant hue of **224 degrees for
  regular and 204 for electric**: the pair really does differ the way it looks
  like it does in the footage, regular deeper and violet-leaning, electric
  brighter and cyan-leaning. Both hues are reproduced exactly in review.css and
  only lifted in value, since the sampled colours come off shadowed street
  photographs (V of 101 and 152 out of 255) and are unreadable as UI chips.
  Regular/electric is the most frequent call a reviewer makes, which is why
  it's the pair worth grounding in real pixels rather than taste.
  **The same sampling did not work for the other classes and wasn't forced.**
  `other_ebike` and `other_road_bike` both came back at 344 degrees — that's
  the red bike-lane paint and brickwork behind the rider, not the bike. Those
  are assigned by taxonomy instead, on an axis that is at least memorable:
  cool hues for the shared/electric family (Citi blues, then teal for other
  e-bikes), warm for a personal non-electric bicycle (bronze), violet for a
  scooter since it isn't a bicycle at all, and grey for `unsure` — the absence
  of an answer should not look like one more category.
  **The readout is a readout, not a second set of controls.** The buttons stay
  in the info pane; the chips take no clicks and carry `pointer-events: none`
  so they can never swallow a press aimed at the clip's scrub bar, which is
  how phone moments get marked. `h` hides them, persisted like the reviewer
  name. They reuse the buttons' own `data-tone`/`data-bike-type` attributes, so
  both resolve the same `--tone-color`/`--bike-color` from one definition and
  the overlay cannot drift from the panel.
  **They anchor to the PICTURE, not the pane** — the fix for the first
  version's real bug. The clip is `object-fit: contain` in a pane whose aspect
  it almost never matches (clips are around 4:3 and tiny — 248x186 native for
  the one measured — while the pane is as tall as the viewport), so it renders
  with black letterbox bands, and anything positioned against the pane floats
  in a band instead of sitting on the image. Measured across window shapes
  that band runs from 0 to 118px, so the chips could be over 100px clear of
  the video and still look correct at whatever size you happened to check.
  There's no CSS selector for a contain-fitted video's rendered content box,
  so review.js computes it (`positionVideoFrame`) and stretches a
  `.video-frame` layer to exactly it; the chips and the still crop live inside
  that. Recomputed on `loadedmetadata` (each clip is cropped around its own
  rider, so dimensions differ per row), on a ResizeObserver (the pane is sized
  in vh and by flex, so it changes without the window doing so), and on a clip
  error. The still crop was subject to the same bug and is fixed by the same
  change, which also puts the two back in line with each other.
  **Where it earns more than convenience**: on a row the reviewer has
  overridden, it also shows what the MODEL said, from §3's write-once
  `bike_type_pred`/`phone_flag_pred`. Those columns exist for §5.3, but this is
  the case where they're useful live — once a reviewer corrects a prefill, the
  algorithm's guess is otherwise no longer visible anywhere on screen. Shown
  only on divergence: on an untouched row the chip already IS the model's
  guess, so the line appearing means exactly "you are overriding the model
  here." `bike_type_pred` is populated on all 285 currently-pending rows;
  `phone_flag_pred` on none, since no phone model has been trained yet, and a
  blank prediction renders nothing rather than an empty chip.
  **Tried and reverted, worth recording**: the three control groups were first
  moved out of the info pane and under the clip, with a colour-accented bar.
  It solved the eye-travel but cost real video height and disliked being
  narrow, and it turned out the readout alone answers the actual need — you
  want to *see* the current values while watching, not to *reach* the controls
  from there. The controls went back; only the colours and the readout stayed.
  Also: `.field-label` lost the lone `#ffd479` it was the only user of, so the
  tool now has one colour for "this labels the thing next to it".

- **2026-07-31 (live §5.3 cross-check in the review tool — landed)**: the
  model-vs-reviewer confusion matrix, per-class precision/recall/F1, and the
  ranked disagreement list now sit in a strip between the review tool's header
  and the clip, recomputed after every Confirm and Undo. 6 new tests
  (292 total). No schema or pipeline change.
  **It computes nothing.** `/api/accuracy` is a thin wrapper over
  `vision/reviewed_accuracy.py` — the same module
  `training/evaluate_reviewed_slice.py` calls, which in turn goes through the
  same `compute_classification_metrics` the training scripts use. So the
  number on screen, the number that CLI prints, and a model's own
  `metrics.json` are three views of one implementation rather than three
  implementations of "precision". A test asserts the endpoint's output equals
  the module's output field for field, because the moment the tool computes a
  metric of its own that guarantee is gone. Recomputed per request rather than
  cached: events.csv is the source of truth, it changes whenever anyone
  confirms a row (including in another window), and reading a few hundred rows
  costs less than reasoning about invalidation would.
  **What it says today**, over the real file: **98.0% agreement on 490 scored
  pairs, 82.4% of the reviewed slice.** Which is also the first thing it made
  obvious — **`scooter` scores 0.00 precision, 0.00 recall, 0.00 F1 on 4
  examples**; every scooter the model has ever seen it called `other_ebike`.
  That is invisible in an aggregate of 98% and exactly what the panel is for.
  It also confirms §2.5.4's `BIKE_TYPE_MIN_IMAGES_PER_CLASS = 20` floor is
  doing its job: scooter has never had enough examples to be trained on, so
  the model cannot predict it at all.
  **Coverage is presented as a first-class number, not a footnote** — the
  strip states how many reviewed rows carried no prediction and how many were
  answered blank or `unsure`. A high agreement rate over a small slice is not
  evidence of much, and the excluded counts are the only way to tell which of
  those you're reading. `unsure` is excluded rather than counted wrong: it
  means "no reliable ground truth here", so scoring it as a disagreement would
  punish the model for a call the human declined to make.
  **Collapsed by default**, with the headline (agreement, n, coverage) in the
  summary line. The matrix is what you open when a number surprises you, not
  something to keep on screen instead of the clip. Rows are true and columns
  predicted, matching `classification_metrics.py`'s orientation so this grid
  and a `metrics.json` can be read against each other without transposing one
  in your head — and the corner cell says so, since a confusion matrix read
  the wrong way round inverts every conclusion drawn from it. Class colours
  from the bike-type palette carry onto the axes and the per-class table.
  `phone_flag` gets a tab of its own and currently reports "not scored yet"
  with the reason: all 595 reviewed rows carry no `phone_flag_pred`, because
  no phone model has been trained. An empty matrix would have read as "the
  model got everything wrong".
  **Layout consequence worth recording**: the video pane's
  `height: calc(100vh - 120px)` had to go. That 120 was a hand-tuned allowance
  for the header plus `main`'s padding, and adding anything above the clip
  would have overflowed the viewport by exactly the height of the new thing.
  The page is now a real flex column — header, strip, then `main` taking the
  remainder — so the clip gets whatever is left whether the strip is open,
  closed, or absent.
- **2026-07-31 (Phase 7, at-the-crossing redesign — landed)**: phone
  judgment moved OFF the evidence clip and onto the live frame buffer,
  judged at the crossing. Motivated by the first real end-to-end read of
  v1 (595 crossings, reviewed labels from the 2026-07-30 pass): at the
  deployed 0.7 threshold the run flagged 82 crossings, 56 of them false —
  P=.317/R=.765, the inverse of §2.4's precision-first policy — and the
  per-frame sweep in metrics.json (P=.558 at the same threshold) had no
  way to show it. Three structural changes, one policy change:
  - **Policy: `phone_flag` means phone use AT the crossing** (user
    decision) — a rider who stops to phone before/after the line is
    acceptable behavior. The old design free-sampled the whole 6s clip
    and could not tell the two apart.
  - **`vision/rider_crops.py`** — the rolling downscaled buffer + the
    entire crop-geometry chain extracted verbatim from `ClipManager`, so
    clips and phone judgment consume ONE implementation; a parity test
    pins the chain. Buffer ownership moved to run_vision.py because clip
    saving is optional but judgment isn't.
  - **`vision/phone_judgment.py`** — `PhoneCrossingJudge`, ClipManager's
    queue/finalize/pop lifecycle applied to judgment: every crossing (no
    direction filter) queued at its crossing frame, judged from
    `PHONE_JUDGE_WINDOW_BEFORE/AFTER_SEC` (±1.0s; retains 32/34 of the
    labelled positives' marks) once the after-window elapses, ~1s after
    the crossing instead of ~3s+encode. The PHONE chip and HUD counter
    are live for the first time — the rider is still on screen when the
    judgment lands. `predict_clip`/`plan_inference_frame_times` deleted;
    `PhoneClassifier` is now purely load_latest + predict_frames +
    aggregate. `EventLogger` no longer takes a phone classifier at all;
    the judge's results flow through the unchanged
    `apply_phone_prediction`/`reconcile_dirty_rows` path, None-contract
    intact. Judgment now also works under `--no-save-clips`.
  - **Training matched to the policy**: the dataset builder maps the
    crossing into clip time (`crossing_offset_in_clip`, exact under start
    truncation), drops marks outside the window (2/34 positives on the
    current labels — excluded, never converted to negatives), and samples
    negatives from the window instead of the whole clip. The review tool
    grew a clip timeline drawing the window, dims out-of-window mark
    ticks, and warns (doesn't block) on marking outside it; it also now
    shows the model's probability + version ("model phone" field, and on
    the override chip) — previously `phone_flag_prob`/`phone_flag_source`
    were rendered nowhere.
  - **`training/sweep_phone_threshold.py`** (+
    `vision/threshold_sweep.py`): the per-CROSSING threshold sweep §5.3
    now requires, with `--labels-csv` joining an external reviewed backup
    by event_id and honesty counters (coverage, unmatched join counts).
    Run against the 2026-07-30 labels it reproduces the numbers above and
    reports the actual finding: NO threshold reaches the 0.9 precision
    floor — v1 needs training data (specifically: labelled footage it
    wasn't trained on), not threshold tuning. `PHONE_DECISION_THRESHOLD`
    raised 0.7 → 0.9 as the least-bad interim operating point, explicitly
    provisional in its comment. `phone_classifier_v1` stamped with its
    first-version `promoted.json` so the §6.2 gate has a recorded
    baseline and a future failed candidate can't serve via the
    highest-v{N} fallback.
  Caveats recorded in §5.3 rather than discovered later: every number
  above is measured on v1's own training video (held-out performance
  unknown until new footage is labelled), and pre-/post-redesign
  probabilities are not comparable — the crossing-window sampling shifts
  the aggregate's distribution, so the sweep must be re-run after the
  next labelled batch, and the clip-decode-vs-live-crop distribution
  difference (§2.4) deserves a one-off sanity check before trusting it.
