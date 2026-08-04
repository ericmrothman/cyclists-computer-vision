"""Tuning constants and schema shared across the vision pipeline.

Kept in one place so every threshold/ratio that affects detection behavior
is visible in a single file, rather than scattered across the modules that
consume them.
"""

from pathlib import Path as _Path


# --- Batch I/O locations (used by run_all.sh + run_vision.py's default
# --input/--output when not explicitly overridden) ---
# Resolved relative to this file's location (repo_root/python/vision/
# config.py) rather than the process's cwd, so these stay correct
# regardless of whether a script is invoked from the repo root, from
# python/, or via run_all.sh's own `cd`.
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
INPUT_VIDEO_DIR = _REPO_ROOT / "data" / "input" / "video" / "to_process"
OUTPUT_VIDEO_DIR = _REPO_ROOT / "data" / "output" / "video"
# All YOLO weights (both YOLOv8 and YOLO11 variants) live in one place —
# see MODELS_DIR below, used to build DETECTION_MODEL_WEIGHTS*/
# POSE_MODEL_WEIGHTS* into full paths rather than bare filenames. A bare
# "yolo11m.pt" handed to YOLO(...) only checks the process's CURRENT
# WORKING DIRECTORY, and silently re-downloads a fresh copy there if it's
# missing — observed firsthand: running run_vision.py from python/
# downloaded a duplicate yolo11m.pt/yolo11m-pose.pt into python/ even
# though models/ already had them. Pointing every weights constant at an
# explicit MODELS_DIR path means every entry point (repo root, python/,
# run_all.sh, wherever) resolves to the exact same on-disk file.
MODELS_DIR = _REPO_ROOT / "models"

# events.csv, crops/thumbnails, and the checkpoint file all live directly
# under data/output/ (a sibling of OUTPUT_VIDEO_DIR, not nested inside
# it) — this is also each script's --data-dir default, so a plain
# `python3 run_vision.py --input ...` (no --output/--data-dir flags)
# always writes the tracked video AND events.csv/crops/checkpoint to the
# same data/output/ tree together, regardless of which directory (repo
# root, python/, wherever) the command happens to be run from.
OUTPUT_DATA_DIR = _REPO_ROOT / "data" / "output"

# --- Camera profiles (docs/SPEC.md §2.6, Phase 3/4) ---
# run_vision.py's --profile flag defaults to this file if not given — the
# hand-authored profile that reproduces the exact two hardcoded tripwires
# earlier versions used before Phase 4's generalized N-tripline engine
# (vision/triplines.py). See that file's own top-of-file _comment field
# for the full rationale. New camera setups get their own profile JSON
# under this same data/camera_profiles/ directory — authored via the
# profile editor tool (§2.8.1) once it lands, not by hand.
DEFAULT_CAMERA_PROFILE_PATH = _REPO_ROOT / "data" / "camera_profiles" / "default.json"





# --- Phone-use detection (docs/SPEC.md §2.4) ---
# The pose-geometry heuristic's tuning constants used to live here: ~120
# lines of hand-diagnosed thresholds and persistence windows
# (EAR_DIST_RATIO, FACE_DIST_RATIO, ELBOW_ANGLE_DIFF_THRESHOLD,
# POSE_SMOOTH_ALPHA, KEYPOINT_CONF_THRESHOLD, SIGNAL_WINDOW/
# SIGNAL_MIN_HITS, PHONE_MIN_HITS, FACE_SUSTAIN_*, PHONE_CROP_*,
# PHONE_CONF_THRESHOLD, PHONE_CONFIRM_*) governing a five-tier
# CALL/VIEW/ASYMMETRY/GENERAL/OBJECT decision. All removed 2026-07-29 with
# the heuristic itself: the whole point of the §2.4 redesign is that these
# were quantities nobody could tune reliably against real footage, and a
# trained classifier learns the equivalent decision boundary from
# reviewer-confirmed labels instead. The constants that replaced them are
# training/inference ones, further down: PHONE_EVIDENCE_WINDOW_SEC,
# PHONE_EVIDENCE_MAX_MARKS, PHONE_TRAINING_DIR, PHONE_MIN_POSITIVE_EXAMPLES,
# PHONE_VAL_RATIO/PHONE_SPLIT_SEED, PHONE_MODELS_DIR/PHONE_MODEL_PREFIX/
# PHONE_TRAIN_SEED.

# --- Detection-model / class tuning ---
# COCO-trained yolov8 weights are trained mostly on standard road/mountain
# bikes. Bulkier step-through bike-share bikes (Citi Bike, etc.) — with
# their basket, fender, and heavier frame — visually read as closer to a
# "motorcycle" to the model than a typical bicycle, and in practice we've
# observed the *same* bounding box flip-flop between being scored as
# class 1 (bicycle) and class 3 (motorcycle) from one frame to the next.
# Since only class 1 was being tracked, a frame where "motorcycle" won
# that toss-up (or bicycle's score dipped under the confidence threshold)
# produced NO bike box at all — even though a rider was clearly visible —
# which could cause a missed tripwire crossing or a dropped track. We
# treat both classes as "bike" candidates to close that gap.
#
# IMPORTANT interaction with NMS: Ultralytics runs non-max suppression
# per-class by default (agnostic_nms=False). That means if the SAME
# physical bike scores above the confidence threshold on BOTH bicycle and
# motorcycle in the same frame — exactly the ambiguity this list exists
# to tolerate — neither box gets suppressed, since as far as stock NMS is
# concerned they're two different classes, not duplicates. The tracker
# then sees two simultaneous, independent detections for one physical
# bike and assigns each its own track ID, which is precisely how one bike
# ends up reported as multiple different bike_ids over a clip (observed:
# two overlapping boxes, "Bike: 98" and "Bike: 8148", drawn on the exact
# same physical bike in the same frame). See DETECTION_AGNOSTIC_NMS_V2
# below for how this was handled historically, and BIKE_MERGE_IOU_THRESHOLD /
# vision/detection.py below for the Phase 2 replacement — a deliberate,
# bike-candidate-only merge pass run BEFORE track IDs are ever assigned,
# per docs/SPEC.md §2.2.
#
# NOTE: Historically, person detection was run through a separate, untracked call
# specifically to keep it out of agnostic_nms's shared suppression pool
# (see PERSON_CLASS_ID / vision/detection.py below) — a bike box could
# otherwise lose the NMS competition to a higher-confidence overlapping
# person box and get silently discarded entirely. Phase 2's merge pass
# (vision/detection.py) fixes this structurally instead: person boxes are
# never included in the bike-candidate merge pool at all, and the unified
# call now runs with agnostic_nms=False (stock per-class NMS), so a person
# box can never suppress a bike box in the first place — see
# vision/detection.py's module docstring.
BIKE_CLASSES = [1, 3]  # bicycle, motorcycle
# Class id for "person" in COCO — named here (rather than a bare 0
# scattered through detection.py/tripwire.py) since Phase 2's unified
# detection call needs to refer to it explicitly alongside BIKE_CLASSES.
PERSON_CLASS_ID = 0
TRACK_CLASSES = [PERSON_CLASS_ID] + BIKE_CLASSES  # person + bike candidates
# (used by debug_detections.py to mark which classes count as "one
# production tracking actually keeps" — see that module.)

# Swapped 'yolov8m.pt' -> 'yolov8l.pt' for higher general recall (small/
# occluded/distant bikes) at the cost of somewhat slower inference —
# reasonable since this is offline batch processing, not a real-time
# pipeline. Note: tested against a case of two near-identical bikes
# almost fully overlapping in 2D (one rider directly behind another) —
# even 'yolov8x.pt' still regressed a single bike box for both riders, so
# this swap does NOT fix that specific failure mode (it's a
# genuinely-ambiguous-instance problem, not a model-capacity one); it's
# still worth the swap for the general recall gains elsewhere in the
# footage.
#
# This is the one off-the-shelf detector the pipeline loads — distinct from
# the CUSTOM-TRAINED classifiers, which are versioned under data/models/
# and located by prefix instead (BIKE_TYPE_MODELS_DIR/PHONE_MODELS_DIR
# below). A POSE_MODEL_WEIGHTS ('yolov8m-pose.pt') was also loaded here
# until 2026-07-29, exclusively to feed the removed phone heuristic
# (docs/SPEC.md §2.4); nothing needs pose keypoints now, so it's gone —
# along with a whole per-rider-per-frame model inference. The weights file
# itself is left in models/ untouched.
DETECTION_MODEL_WEIGHTS = str(MODELS_DIR / 'yolov8m.pt')


# Inference resolution for the person/bike detector. Source footage here
# is 4K; downscaling all the way to 1280 before the model ever sees the
# frame shrinks exactly the kind of object (a bike-share bike crossing at
# a normal distance, not right up against the lens) that's most likely to
# fall below the confidence threshold. Bumped up from 1280 -> 1920 to
# reduce that loss, at the cost of slower per-frame inference.
DETECTION_IMGSZ = 1920

# Track "coasting": ByteTrack keeps a track ID alive internally for a few
# frames even if no detection arrives that frame, but it won't hand us a
# box during that gap — so a rider who's genuinely ambiguous (see
# BIKE_CLASSES above) can drop below the confidence threshold for a frame
# or two, meaning no box is drawn AND a tripwire crossing that happened
# during that exact gap can be missed entirely. We bridge gaps up to this
# many frames by extrapolating a short-lived synthetic box (constant
# velocity from the last two real observations) for any bike_id seen
# recently but missing from the current frame's detections.
# Raised from 8 -> 15 alongside the detection conf drop (0.15 -> 0.10,
# see previous versions) as a second, complementary lever against missed
# bikers: bikes were dropping out of detection for longer stretches than
# 8 frames could bridge before either reappearing or crossing the
# tripwire, so crossings happening mid-gap were still going unrecorded.
BIKE_COAST_MAX_FRAMES = 15


# --- Frame-selection tuning for saved crops/thumbnails ---

# Rather than always saving the crop from the exact frame where the bike's
# bbox first touches the tripwire (which can be blurry, motion-blurred, or
# caught at an awkward angle/partial occlusion), we look at a small window
# of frames before/after the crossing and pick whichever gives the
# sharpest, most complete view of the bike. This matters most if these
# crops/thumbnails are ever used as training data for a bike-type
# classifier down the line — a bad training image is much easier to avoid
# saving now than to fix after the fact, once the footage is gone.
FRAME_SELECT_WINDOW_BEFORE = 5
FRAME_SELECT_WINDOW_AFTER = 5

# --- Phase 5/10: evidence clips + per-crossing review (docs/SPEC.md
# §2.7) ---
# EVERY tripline-claimed crossing (not just a flagged one — see §2.7's
# 2026-07-25 redesign) gets a short mp4 clip in ADDITION to its still
# crop/thumbnail — a few seconds of context around the crossing frame,
# cropped/padded around the track's own box history, saved to
# data/output/clips/<video_stem>/bike_<id>.mp4 (see vision/clips.py).
# One clip per crossing (keyed by bike_id alone, not by flag_type — see
# clips.py's module docstring for the 2026-07-25 redesign away from
# per-flag clips). These control how many seconds of buffer to capture
# on each side of the crossing frame.
CLIP_SECONDS_BEFORE = 3
CLIP_SECONDS_AFTER = 3

# ClipManager buffers several seconds' worth of frames for every

# in-flight pending clip while waiting for its capture window to fully
# elapse — at full 4K resolution that's multiple GB even for just a
# couple of simultaneously-pending clips. A clip only ever needs to show
# a rider-sized crop, so every buffered frame is downscaled by this
# factor up front (and the corresponding box-history coordinates scaled
# down to match before cropping/padding) — reviewer-visible quality is
# unaffected, since the discarded detail is background footage well
# outside the crop region anyway.
CLIP_BUFFER_SCALE = 0.5

# More generous than the still-crop pad ratio (geometry.pad_and_clip_box's
# own default, 0.25) since the rider moves around within frame across a
# several-second clip, not just one instant.
CLIP_PAD_RATIO = 0.6

# A tracked bounding box (and its CLIP_PAD_RATIO-padded crop) can
# legitimately be an extreme shape for a frame or two — a bike seen
# nearly edge-on, a partial detection at the frame's edge — which, left
# uncorrected, produces an evidence clip cropped to a barely-viewable
# sliver a reviewer can't identify anything in. geometry.
# expand_box_to_aspect() grows (never shrinks/distorts) every crop toward
# this width/height ratio before _canonical_size picks the clip's shared
# output size, so clips consistently show enough surrounding context to
# actually be reviewable. 4:3 was picked as a plain, familiar "video-ish"
# ratio wide enough to never look like a sliver, without being so wide it
# pulls in a lot of irrelevant background on a box that was already a
# reasonable shape.
CLIP_TARGET_ASPECT_RATIO = 4 / 3

# clips.py encodes every evidence clip by piping cropped frames directly

# into a single ffmpeg process (libx264, yuv420p pixel format for maximum
# browser/H.264 compatibility, +faststart for immediate playback start) —
# no cv2.VideoWriter intermediate file, and no separate transcode pass.
# ffmpeg is therefore a HARD dependency whenever clip generation is
# enabled (ClipManager raises at construction time if it's missing from
# PATH) rather than a best-effort nice-to-have with a silent fallback —
# see clips.py's module docstring for the full before/after rationale
# (a previous version wrote OpenCV's "mp4v" FourCC first, which browsers
# can't decode in an HTML5 <video> element, then re-encoded that to H.264
# in a second ffmpeg pass; this collapses both steps into one).


# --- Per-crossing review (docs/SPEC.md §2.7, 2026-07-25 redesign) ---
# review_queue.csv (one row per (bike_id, flag_type), reviewed
# separately from events.csv) is RETIRED. Every tripline-claimed
# crossing now gets exactly one clip and one events.csv row; the review
# tool (python/tools/review_tool/app.py) reads/corrects/writes that same
# row directly — see CSV_FIELDNAMES below. There is no second file to
# keep in sync with events.csv anymore.

# Valid events.csv `review_status` values (docs/SPEC.md §2.7.3): every
# crossing starts "pending"; the review tool advances a row to
# "reviewed" once a human has confirmed (or corrected)
# direction/phone_flag/bike_type for it, stamping reviewed_by/
# reviewed_at at the same time.
EVENT_REVIEW_STATUS_PENDING = "pending"
EVENT_REVIEW_STATUS_REVIEWED = "reviewed"
EVENT_REVIEW_STATUSES = [EVENT_REVIEW_STATUS_PENDING, EVENT_REVIEW_STATUS_REVIEWED]

# The bike-type taxonomy (docs/SPEC.md §2.5) reviewers pick from in the
# review tool's bike_type dropdown — one shared list so the pipeline,
# review tool, and (eventually) a bike-type classifier can never define
# three different sets of categories. "unsure" is a legitimate reviewer
# answer (visually ambiguous crop/clip), not an error state.
BIKE_TYPE_CLASSES = [
    "electric_citibike", "regular_citibike", "other_ebike",
    "other_road_bike", "scooter", "unsure",
]

# --- Phase 6: bike-type training dataset builder (docs/SPEC.md §2.5.4,
# python/vision/dataset.py) ---
# Where python/training/build_bike_type_dataset.py writes versioned
# train/val splits, one v{N}/ per run — never overwritten, same
# never-overwrite convention as data/models/bike_type_classifier_v{N}/
# (§2.5.5/§2.5.7) so old splits stay on disk for comparison as more
# reviewed examples accumulate.
BIKE_TYPE_TRAINING_DIR = _REPO_ROOT / "data" / "training" / "bike_type"

# The 5 real taxonomy classes a classifier is actually trained on.
# BIKE_TYPE_CLASSES above additionally includes "unsure" for the review
# tool's dropdown — a legitimate REVIEWER answer (visually ambiguous
# crop/clip) but not a trainable class: an "unsure" row means "no
# reliable ground truth for this crop," not a sixth category to predict.
BIKE_TYPE_TRAINABLE_CLASSES = [c for c in BIKE_TYPE_CLASSES if c != "unsure"]

# Minimum reviewed images required before a class is included in a
# training split at all (docs/SPEC.md §2.5.4, §7's open question) —
# better to report "not enough data for scooter yet" than to ship a
# class with a meaningless confidence score. This is a starting floor
# per §7; revisit once real labeling volume exists.
BIKE_TYPE_MIN_IMAGES_PER_CLASS = 20

# Fraction of each usable class's reviewed images held out for
# validation — the split is stratified PER CLASS (§2.5.4) specifically
# so a common class like regular_citibike can't dominate the split
# ratios in a way that starves a rare class like scooter in validation.
BIKE_TYPE_VAL_RATIO = 0.2

# Shuffle seed for the train/val split — fixed so re-running the dataset
# builder against an unchanged events.csv snapshot always reproduces the
# exact same split (matters once a training run cites "dataset version
# v{N}" as its evaluation basis, §5.3/§6.2).
BIKE_TYPE_SPLIT_SEED = 42

# --- Phase 6: bike-type classifier training script (docs/SPEC.md §2.5.5,
# python/vision/bike_type_training.py / python/training/train_bike_type.py) ---
# Trained classifiers are versioned separately from the dataset splits
# they're trained on (BIKE_TYPE_TRAINING_DIR above) — a `data/models/`
# sibling of the top-level `models/` directory (which holds the
# pretrained YOLO detection/pose weights this repo ships with;
# `data/models/` holds weights THIS repo has itself produced). Directory
# name is `bike_type_classifier_v{N}` (not nested `v{N}/` the way the
# dataset splits are) per §2.5.5/§2.5.7's own stated convention — see
# vision/dataset.py's next_version_dir(prefix=...)/latest_version_dir(),
# reused as-is by the training script rather than a second versioning
# implementation.
BIKE_TYPE_MODELS_DIR = _REPO_ROOT / "data" / "models"
BIKE_TYPE_MODEL_PREFIX = "bike_type_classifier_"

# Base model fine-tuned for bike-type classification: YOLO11's smallest
# classification variant (§2.5.5 — "start with YOLO11's classification
# variant... fine-tuned on the crops"). Resolved to a full path under the
# shared MODELS_DIR, same "always resolve to the exact same on-disk file
# regardless of cwd" rationale as DETECTION_MODEL_WEIGHTS above;
# Ultralytics auto-downloads it to this exact path the first time it's
# missing (verified: fetches from the ultralytics/assets GitHub release,
# same mechanism as every other *_WEIGHTS constant here).
BIKE_TYPE_CLASSIFIER_BASE_WEIGHTS = str(MODELS_DIR / "yolo11n-cls.pt")

# Deliberately modest defaults — this dataset is going to be small
# (dozens to low hundreds of images per class, §2.5.4's floor is 20) for
# a long time yet, so there's no benefit to a large imgsz/epoch count
# that just risks overfitting faster. Revisit once real training runs
# exist to look at (an actual loss curve, not a guess).
BIKE_TYPE_TRAIN_EPOCHS = 30
BIKE_TYPE_TRAIN_IMGSZ = 224
BIKE_TYPE_TRAIN_SEED = 42



# --- Phase 8: live batch-run preview (docs/SPEC.md §2.8.2) ---
# Every this-many-frames, run_vision.py overwrites one small downscaled
# JPEG with whatever `annotated_frame` it just built that iteration (see
# vision/preview.py) — purely additive, read-only from the run-launcher's
# perspective (python/tools/run_launcher/), which polls/displays it while
# a run is in progress. Deliberately NOT tied to CHECKPOINT_EVERY: a
# preview needs to feel "live" (a couple of refreshes per second), while
# the checkpoint only needs to be current enough to bound crash-recovery
# loss.
PREVIEW_DIRNAME = "_preview"
PREVIEW_EVERY_FRAMES = 15
# Downscale factor applied before JPEG-encoding the preview frame — the
# viewer panel is small, so there's no reason to ship a full-res 4K frame
# over localhost every fraction of a second.
PREVIEW_SCALE = 0.5
PREVIEW_JPEG_QUALITY = 80

# --- Crash-resilience tuning ---


# How often (in frames) to overwrite the on-disk checkpoint file with the
# last successfully processed frame number. Small enough that a crash
# doesn't lose much progress, large enough not to add meaningful I/O
# overhead on long runs.
CHECKPOINT_EVERY = 100

# --- Output-video segmentation (crash resilience) ---
# cv2.VideoWriter only writes a playable mp4 (finalizes the moov atom/
# trailer) on a clean .release() — if the process dies mid-run (exception,
# OOM kill, force-quit, power loss) before that final release() call, the
# ENTIRE output file is unplayable, not just the unprocessed tail. This
# was observed firsthand: a ~10-minute run that got interrupted partway
# through produced one fully corrupted mp4 with nothing recoverable from
# it, despite most of the video having already been correctly annotated
# and written.
#
# Rather than writing one single VideoWriter for the whole run, run_vision.py
# rotates to a brand-new segment file every this-many-seconds of output
# video, cleanly release()-ing the finished segment the instant it's full.
# Every segment older than the currently-open one is a complete,
# independently playable .mp4 on disk *while the run is still going* — a
# hard kill can cost at most one in-progress segment's worth of footage,
# never the whole video. On a normal successful finish, all segments are
# stitched back into one continuous file at the originally-requested
# output path (ffmpeg -f concat -c copy — fast stream-copy, no
# re-encode, since every segment shares identical codec/fps/resolution);
# the individual segment files are left on disk afterward too, as a
# fallback. Set to 0 to disable segmenting entirely and revert to the old
# single-writer-for-the-whole-run behavior.
OUTPUT_VIDEO_SEGMENT_SECONDS = 60

# events.csv column order. Defined once so both the incremental

# (per-event) writer and the end-of-run reconciliation pass agree on the
# exact same schema.
#
# "claimed_by_line" (Phase 4, docs/SPEC.md §3/§6.1): name of whichever
# vision/triplines.py Tripline first claimed this track_id — e.g.
# "main_flow" or "bottom_right_corner" in the default profile (see
# data/camera_profiles/default.json). Lets every `direction` value be
# traced back to exactly which tripwire/rule produced it, per §6.1's
# "you must always be able to answer what produced this specific claim"
# requirement. Only populated by run_vision.py (which uses
# vision.triplines.TriplineSet); defaults to "" for compatibility.
# "clip_path"/"review_status" (Phase 5/10, docs/SPEC.md §2.7/§3): the
# evidence clip (see vision/clips.py) for this crossing, and its review
# state. EVERY crossing gets exactly one clip and starts "pending" — see
# EVENT_REVIEW_STATUSES above (there is no "n/a"/unflagged case anymore;
# that was the old flag-only design). "direction"/"phone_flag"/
# "bike_type" are the ALGORITHM's prefilled guess at write time; the
# review tool (python/tools/review_tool/app.py) overwrites these three
# fields in place with the reviewer's confirmation/correction, and stamps
# review_status="reviewed" + reviewed_by/reviewed_at at the same time.
# This is the single source of truth for review state — there is no
# separate review_queue.csv anymore (retired 2026-07-25; see the
# "Per-crossing review" comment above).
#
# "phone_flag_prob"/"phone_flag_source" (Phase 7, docs/SPEC.md §2.4,
# §3, §6.1): the trained phone-use classifier's raw per-crossing
# probability and version trace (e.g. "model:phone_classifier_v2") at
# write time — blank until a trained version exists.
# "phone_evidence_times" (§2.4.1, §2.7.3): the evidence clip playback
# timestamps (seconds) the reviewer DELIBERATELY MARKED as the clearest
# phone-use frames when confirming phone_flag=True — they scrub the clip
# to each such frame and hit "Mark phone moment" (key m) in the review
# tool, which is a deliberate action, not a passive read of wherever the
# looping clip happened to be at Confirm time. Stored as a ";"-separated
# ascending list ("2.5;7.25"), one-element for the common single-mark
# case; ";" rather than "," so the value never needs CSV quoting and stays
# greppable. PLURAL because one crossing can show phone use at several
# genuinely different-looking moments (phone raised, lowered, raised again
# at a new angle) and each is a separate training anchor — see
# PHONE_EVIDENCE_WINDOW_SEC/PHONE_EVIDENCE_MAX_MARKS below. The dataset
# builder samples a short window around EACH anchor rather than blindly
# across the whole clip. Blank for phone_flag=False rows (any frame of a
# rider not on a phone is a valid negative, so there's nothing to anchor)
# and for any row not yet reviewed.
CSV_FIELDNAMES = [
    "event_id", "video_source", "track_id", "crossed_frame", "crossed_time_sec",
    "direction", "claimed_by_line", "phone_flag", "phone_flag_prob", "phone_flag_source",
    "phone_flag_pred", "phone_evidence_times", "crop_path", "thumb_path",
    "clip_path", "review_status", "reviewed_by", "reviewed_at",
    "bike_type", "bike_type_source", "bike_type_pred", "created_at",
]

# --- Why *_pred exists (docs/SPEC.md §5.3), added 2026-07-29 ---
# `bike_type` and `phone_flag` hold the CURRENT BEST value: the algorithm's
# prefilled guess while a row is pending, and the reviewer's confirmation or
# correction once it's reviewed. The review tool writes the reviewer's value
# into that same column (api_save's EDITABLE_FIELDS loop), which means the
# algorithm's original guess was DESTROYED the moment a human touched the
# row.
#
# That silently made §5.3's headline evaluation impossible to compute. §5.3
# asks for each classifier's prefilled guess to be cross-checked against the
# reviewer's final value on the reviewed slice — and calls that "the actual
# ground truth that matters for the story, not just held-out-split
# performance." Held-out precision measures a model against its own
# dataset's val split; this measures it against what a human said about real
# crossings. You cannot compute it if the guess is gone.
#
# So the guess now gets its own write-once column. `*_source` already
# described the algorithm's original guess rather than the published value
# (§6.1's last paragraph is explicit that reviewed_by/reviewed_at supersede
# it) — these columns simply make the guess's VALUE as traceable as its
# provenance already was. Written by the pipeline, never by the review tool,
# never overwritten by anything.
#
# Note what this does NOT recover: every row reviewed before this landed has
# already lost its prefill, so *_pred is permanently blank for those. The
# cross-check covers rows reviewed from here on, and reports its own coverage
# rather than implying it saw everything (see vision/reviewed_accuracy.py).
#
# `direction` deliberately has no `direction_pred`. It's a geometric tripline
# rule, not a trained classifier — §5.3 is titled "Classifier evaluation" and
# direction's accuracy question is an A/B one (§5.2, does a pipeline change
# move the numbers), which is answered by re-running footage rather than by a
# per-row prediction/truth pair.


# --- events.csv field ownership (single source of truth) ---
# Every CSV_FIELDNAMES column is owned by exactly one of three parties,
# and each party has its own explicit list here so "who is allowed to
# overwrite this field, and when" is never re-derived ad hoc in the two
# places that rewrite rows already on disk (vision/events.py's
# reconcile_dirty_rows, tools/review_tool/app.py's api_save):
#
# - EVENT_EDITABLE_FIELDS: the algorithm's own prefilled guess at
#   write time, which a human reviewer may CORRECT. Owned by the review
#   tool from that point on — see EDITABLE_FIELDS below (imported, not
#   redeclared, by tools/review_tool/app.py).
# - EVENT_RECONCILABLE_FIELDS: fields whose true value can only be known
#   slightly AFTER a crossing's row is first written (the phone-use
#   classifier, which can't run until the evidence clip exists, or that
#   clip itself taking longer to encode than the row took to finalize —
#   see events.py's apply_phone_prediction/attach_clip). Owned by the
#   pipeline itself, and ONLY the pipeline —
#   reconcile_dirty_rows must never touch a field outside this list, and
#   must never touch a row a human has already reviewed (see that
#   method's docstring).
# - Everything else in CSV_FIELDNAMES (event_id/video_source/track_id/
#   crossed_frame/crossed_time_sec/direction's initial write/
#   claimed_by_line/crop_path/thumb_path/created_at, plus review_status/
#   reviewed_by/reviewed_at/phone_evidence_times/bike_type_pred/
#   phone_flag_pred) is either write-once context or bookkeeping the review
#   tool alone stamps — no separate list needed for those. The two *_pred
#   columns are write-once by the PIPELINE and belong to no list on purpose:
#   being in EVENT_EDITABLE_FIELDS would let the review tool overwrite the
#   very guess they exist to preserve, which is the bug they fix (see their
#   comment above CSV_FIELDNAMES). phone_flag_pred is the one exception to
#   "write-once at finalize", since like phone_flag it can't be known until
#   the clip exists — it's in EVENT_RECONCILABLE_FIELDS below for that
#   reason, and reconcile still refuses to touch a reviewed row.
#   Note that phone_evidence_times is deliberately NOT in
#   EVENT_EDITABLE_FIELDS despite the review tool being what writes it:
#   the pipeline never fills it in, so there is no prefilled guess for a
#   human to "correct", and its value is conditional on phone_flag
#   (required when True, force-blanked when False). api_save handles it
#   explicitly for that reason — see the comment above EDITABLE_FIELDS in
#   tools/review_tool/app.py.
EVENT_EDITABLE_FIELDS = ["direction", "phone_flag", "bike_type"]
# phone_flag_prob/phone_flag_source joined this list on 2026-07-29 with the
# §2.4.1 inference wiring, and they have to travel with phone_flag rather
# than being written once at finalize time: the trained classifier can only
# run after a crossing's evidence CLIP exists (vision/phone_classifier.py),
# which is strictly later than the row's first write, so all three values
# arrive together through reconcile_dirty_rows. Leaving prob/source out
# would put a True flag on disk with a blank probability and no record of
# which model version produced it — untraceable, and useless for tuning
# PHONE_DECISION_THRESHOLD against real runs.
EVENT_RECONCILABLE_FIELDS = [
    "phone_flag", "phone_flag_prob", "phone_flag_source", "phone_flag_pred", "clip_path",
]

# --- Model promotion gate (docs/SPEC.md §6.2) ---
# How much a class's PRECISION may drop against the previous version before
# a candidate is refused. §6.2 left the exact tolerance as an open question
# (§8); this is the starting answer, to be revisited once there are enough
# trained versions to see how much run-to-run noise a val split of this size
# actually has.
#
# Recall gets NO tolerance — a drop of any size blocks. That asymmetry is
# deliberate and matches what the two numbers cost here: losing recall means
# the pipeline stops surfacing real events, and a crossing never surfaced is
# never reviewed, so nothing downstream can recover it. A precision dip
# costs reviewer time on a false flag, which the review pass catches by
# construction (§2.7.4). Never one aggregate accuracy number for either —
# a rare class (scooter, or phone-use positives) is trivially masked by an
# aggregate dominated by common ones.
MODEL_PROMOTION_PRECISION_TOLERANCE = 0.02

# Filename of the marker a promoted version carries inside its own
# {prefix}v{N}/ directory. Presence = "this version passed the §6.2 gate and
# may serve inference"; the file's contents are the verdict that promoted it,
# for auditability.
#
# Why a per-version marker rather than a single pointer file: it can't drift
# out of sync with the directory it describes, it survives a version being
# copied or archived, and it makes "which versions were ever promoted" a
# glob instead of a parse. See vision/promotion.py for the resolution rule,
# including why an un-gated models dir still falls back to highest-N.
PROMOTION_MARKER_FILENAME = "promoted.json"







# --- Raw-detection diagnostic logging (vision/debug_detections.py,
# --debug-detections flag) ---
# Deliberately much lower than any production conf threshold (0.10 on the
# model.track() call) — the whole point of this diagnostic pass is to
# surface detections that production tracking is currently throwing away,
# so we can tell a "just below threshold" miss apart from a genuine
# "model has never seen this bike shape" miss. See debug_detections.py
# module docstring for the full rationale.
DEBUG_DETECTIONS_CONF = 0.02


# --- Burned-in video overlay typeface (vision/overlay.py) ---
# The HUD counters and alert banners are drawn in IBM Plex Mono SemiBold, the
# same typeface the two web tools use, so a frame grabbed out of an output
# video looks like it belongs with the rest of the project rather than like
# stock OpenCV.
#
# It has to be a TTF, and it has to be rendered by Pillow: cv2.putText can
# only use OpenCV's built-in Hershey vector fonts, and this build of OpenCV
# has no `cv2.freetype` module (which would otherwise load a TTF directly).
# Pillow is already a dependency via ultralytics, so this costs no new
# install. Mono matters more here than anywhere else in the project — the
# counters change every frame, and a proportional font makes the numbers
# jitter sideways as digits change width.
#
# Lives in the same directory as the tools' woff2 files: one font store for
# the repo rather than a second copy under vision/. The web tools serve that
# directory over HTTP (see tools/_shared/static/type.css); this just reads a
# file off disk.
# Two weights, because the HUD sets its labels apart from its numbers by
# weight: "Confirmed Riders:" recedes in regular, "42" lands in semibold. In a
# properly built monospace family every weight shares one advance width (IBM
# Plex Mono does — verified), which is exactly what lets a label and its value
# be drawn as two separate runs and still align perfectly.
_OVERLAY_FONT_DIR = _REPO_ROOT / "python" / "tools" / "_shared" / "static" / "fonts"
OVERLAY_FONT_PATHS = {
    "regular": str(_OVERLAY_FONT_DIR / "IBMPlexMono-Regular.ttf"),
    "bold": str(_OVERLAY_FONT_DIR / "IBMPlexMono-SemiBold.ttf"),
}


# sv.LineZone (via vision/triplines.py's Tripline) requires a tracked box
# to be seen consistently on its new side of the tripwire for this many
# consecutive frames before counting it as a genuine crossing — guards
# against a box that jitters back and forth across the line for a frame or
# two without truly crossing. 1 means "confirmed as soon as we see it
# cleanly on the new side for 2 consecutive frames" (LineZone's internal
# minimum), which is the closest match to the pre-rebuild instant-straddle
# trigger while still getting LineZone's side-history debounce for free.
#
# RESTORED 2026-07-29: this constant was inadvertently dropped from
# config.py in commit d32e44c while triplines.py:120 still read it, which
# made run_vision.py raise AttributeError before processing a single frame.
# Value is the original 1, recovered from git — not a re-tune.
LINE_ZONE_MIN_CROSSING_THRESHOLD = 1


# --- Trap-style tripline duplicate-claim guard (vision/triplines.py) ---
# 2026-07-29 diagnosis: the "unconditional_wrong_side" rule (e.g.
# data/camera_profiles/default.json's "line_2", trapping the bottom-right
# corner) claims a track_id the FIRST frame its box-center sits on the
# trap side — unlike a bidirectional/counting_only line, it never needs
# an actual side-flip crossing to fire. That makes it uniquely vulnerable
# to ordinary tracker ID churn (occlusion, a bicycle/motorcycle
# reclassification blip, or just a frame-edge/close-up detection dropout —
# see BIKE_COAST_MAX_FRAMES above): every time the SAME physical bike
# lingering in the trap zone gets reassigned a brand-new track_id, the
# trap treats it as a brand-new wrong-way rider and claims it again.
# Confirmed against real events.csv output: ~half of one video's "line_2"
# rows arrived in tight clusters of 2-3 DIFFERENT track_ids within 0-15
# frames of each other, all sitting in the same spot — the signature of
# one physical bike being double- (or triple-) counted, not several
# distinct riders.
#
# TriplineSet._is_trap_duplicate (triplines.py) guards against this:
# before letting a not-yet-claimed track_id be claimed by an
# "unconditional_wrong_side" line, it checks whether that track's CURRENT
# box overlaps (IoU) a box claimed by a trap-style line within the last
# BIKE_COAST_MAX_FRAMES frames — if so, it's treated as a re-ID of the
# same physical bike and the claim is silently skipped (logged once, not
# claimed) rather than double-counted. Deliberately scoped to trap-style
# lines only: a bidirectional/counting_only line requires a genuine
# side-flip to fire at all, which a re-ID starting already past the line
# can never trigger, so those lines were never vulnerable to this failure
# mode and don't need the guard.
#
# Set noticeably higher than BIKE_MERGE_IOU_THRESHOLD (0.55 — the
# same-frame bicycle/motorcycle merge threshold) on purpose: a genuine
# re-ID's box should coincide almost exactly with its predecessor's
# last-seen box (~0.8-1.0 IoU in practice), whereas two truly DIFFERENT
# riders both passing through the trap zone within the same short window
# rarely overlap this much — trading a small false-negative risk (two
# genuinely distinct, heavily-overlapping riders in the trap zone within
# the window counted as one) for eliminating the much more common
# false-positive (one rider counted twice). Re-tune upward/downward from
# the "[triplines] suppressing duplicate trap claim" log lines
# TriplineSet prints whenever this guard actually fires.
TRAP_DUPLICATE_IOU_THRESHOLD = 0.6

# --- Phase 2: unified detection/tracking (docs/SPEC.md §2.2) ---
# Minimum IoU between two SAME-FRAME, DIFFERENT-CLASS bike-candidate boxes
# (i.e. one scored "bicycle", the other "motorcycle") for them to be
# treated as the same physical object — see vision/detection.py's
# merge_bike_candidates(). The higher-confidence box is kept, the other is
# dropped, BEFORE either one ever reaches the tracker, so the tracker only
# ever sees (and assigns a track ID to) a single box for that bike this
# frame. This is a deliberate, bike-candidate-only replacement for
# DETECTION_AGNOSTIC_NMS_V2 (which pooled NMS suppression across every
# class in the call, including person — see the "IMPORTANT interaction
# with NMS" comment above BIKE_CLASSES for the exact bug that caused,
# already fixed structurally by keeping person out of this merge pool
# entirely).
#
# Set relative to Ultralytics' own default per-class NMS IoU threshold
# (0.7): slightly lower, since the two competing class-scored boxes for
# one physical bike are frequently NOT pixel-identical (a tighter
# bicycle-scored crop vs. a looser motorcycle-scored one), so requiring
# the full 0.7 would let some real duplicates slip through unmerged.
BIKE_MERGE_IOU_THRESHOLD = 0.55

# Confidence/resolution for the Phase 2 unified model.predict() call (see
# vision/detection.py) — same values earlier versions used for its separate bike-only
# .track() call, now shared by the single combined person+bike call.
UNIFIED_DETECTION_CONF = 0.10
UNIFIED_DETECTION_IMGSZ = DETECTION_IMGSZ

# --- Phase 7: phone-use classifier (docs/SPEC.md §2.4) ---
# The per-frame phone_features.csv sidecar (PHONE_FEATURES_CSV_FIELDNAMES,
# PHONE_FEATURE_BUFFER_MAXLEN) lived here: raw wrist-ear/face distance
# ratios, elbow-angle asymmetry and phone-object hits, one row per frame,
# written so a classifier could be trained on the heuristic's own
# uncollapsed intermediate values. Removed 2026-07-29 — the redesigned
# classifier (§2.4.1) trains on IMAGE FRAMES sampled from each crossing's
# evidence clip, not on hand-engineered pose scalars, so the sidecar had no
# consumer left. Its training-data role is now filled by the clips
# themselves plus the reviewer-marked anchors in events.csv's
# phone_evidence_times (§2.7.3).

# Where python/training/build_phone_dataset.py writes versioned
# train/val image splits, one v{N}/ per run — never overwritten, same
# convention as BIKE_TYPE_TRAINING_DIR/BIKE_TYPE_MODELS_DIR above. Layout
# is data/training/phone_use/v{N}/{train,val}/{true,false}/*.jpg, matching
# the bike-type builder's so the same training code shape works on both.
PHONE_TRAINING_DIR = _REPO_ROOT / "data" / "training" / "phone_use"

# --- Frame sampling (docs/SPEC.md §2.4.1) ---
# How many frames the builder keeps from the window around EACH
# reviewer-marked anchor. The point of the anchor is that every frame near
# it genuinely shows the phone use, so a handful is enough — pushing this
# higher mostly adds frames that differ by milliseconds.
PHONE_FRAMES_PER_MARK = 4

# How many frames to free-sample across the whole clip for a negative. Any
# frame of a rider not using a phone is a valid negative (no anchor
# needed), so these spread evenly across the clip's full duration to catch
# the rider at different distances, angles, and occlusions.
PHONE_NEGATIVE_FRAMES_PER_CLIP = 6

# Hard ceiling on frames contributed by any ONE crossing, positive or
# negative. A crossing is one rider, one bike, one outfit, one lighting
# condition: past a handful of frames the extra ones are near-duplicates
# that teach the classifier to recognize THAT CYCLIST rather than the
# behavior. Bounds a multi-mark positive (PHONE_EVIDENCE_MAX_MARKS ×
# PHONE_FRAMES_PER_MARK could otherwise reach 20).
PHONE_MAX_FRAMES_PER_CROSSING = 12

# --- Quality gate (docs/SPEC.md §2.4.1) ---
# The builder samples this multiple of the frames it actually needs, scores
# every candidate, and keeps the best — so the gate is comparative ("drop
# the worst frames in this window") rather than a fixed pass/fail that
# might reject every frame in a window and contribute nothing.
PHONE_FRAME_CANDIDATE_MULTIPLIER = 3

# Absolute floor on variance-of-Laplacian (a standard cheap blur proxy:
# low variance = few sharp edges = blurry). Applied AFTER the comparative
# ranking above, so a frame is dropped even when it's the best available in
# its window — a window where the rider is a smear of motion blur should
# contribute nothing rather than contribute its least-bad smear. Tuned
# against these clips' own downscaling (CLIP_BUFFER_SCALE), so re-check it
# if that changes.
PHONE_BLUR_MIN_VARIANCE = 20.0

# Cap on how far the negative class may outnumber the positive class in
# FRAME count. Most crossings aren't phone use, so left uncapped the split
# would run heavily negative — extreme enough that class weighting alone
# gets unstable and val precision on the rare class swings on a handful of
# frames. The builder subsamples negative CROSSINGS (deterministically,
# via PHONE_SPLIT_SEED) until the ratio holds, and reports how many it
# dropped. This works WITH the training script's class weighting, not
# instead of it.
PHONE_MAX_NEGATIVE_FRAME_RATIO = 3.0

# Phone-use is a binary label (True/False), and confirmed positives are
# inherently much rarer than negatives (most crossings aren't phone use)
# — there's no "insufficient class" floor the way bike-type's 5-way
# taxonomy needs per class, just one floor on the rarer class (positives)
# below which training a classifier at all is more likely to overfit
# noise than learn anything real. Starting floor, same "revisit once real
# labeling volume exists" caveat as BIKE_TYPE_MIN_IMAGES_PER_CLASS.
PHONE_MIN_POSITIVE_EXAMPLES = 20

# --- Positive frame-selection anchors (docs/SPEC.md §2.4.1, §2.7.3) ---
# Total width, in seconds of clip time, of the sampling window the dataset
# builder centers on each reviewer-marked evidence timestamp
# (events.csv's phone_evidence_times). Evidence clips run about
# CLIP_SECONDS_BEFORE + CLIP_SECONDS_AFTER = 6s, so 1.0s is a window wide
# enough to yield a few usable frames after the quality gate drops the
# blurry ones, but narrow enough that every frame in it still shows the
# moment the reviewer actually pointed at — which is the entire reason
# this anchor exists instead of sampling the whole clip.
PHONE_EVIDENCE_WINDOW_SEC = 1.0

# Cap on how many moments a reviewer can mark for ONE crossing. Marking
# several is encouraged when the phone use LOOKS genuinely different at
# each (raised, lowered, re-raised at a new angle) — that's pose diversity
# the classifier can actually learn from. It stops paying off fast, though:
# frames from one crossing are one rider, one bike, one jacket, one
# lighting condition, so an unbounded mark count mostly buys near-duplicate
# frames while letting a single crossing dominate the (already rare)
# positive class. Marks closer together than PHONE_EVIDENCE_WINDOW_SEC are
# collapsed to one by the review tool, since their windows would overlap
# anyway.
PHONE_EVIDENCE_MAX_MARKS = 5

# Stratified (separately within the True group and the False group, same
# rationale as BIKE_TYPE_VAL_RATIO) train/val split ratio + shuffle seed.
#
# CRITICAL, and different from bike-type: the split must be GROUPED BY
# event_id — every frame sampled from one crossing goes to train or to
# val, never split across both. Multiple frames from one crossing (and
# especially multiple marked windows within one crossing) are near
# duplicates of each other: same rider, same clothing, same background,
# frames apart. Split those across train/val and the model can score well
# on validation by recognizing the rider rather than the behavior, which
# makes val precision/recall fiction — and those are exactly the numbers
# §6.2's promotion gate trusts to decide whether a new version regressed.
# Grouping by event_id is what keeps that gate honest.
PHONE_VAL_RATIO = 0.2
PHONE_SPLIT_SEED = 42

# Trained phone-use classifiers are versioned the exact same way as
# bike-type classifiers (`data/models/phone_classifier_v{N}/`) — reusing
# `vision.dataset.next_version_dir`/`latest_version_dir` with this
# prefix, one shared versioning implementation for both classifiers (see
# vision/dataset.py's own docstring for why that function takes a
# `prefix` at all).
PHONE_MODELS_DIR = _REPO_ROOT / "data" / "models"
PHONE_MODEL_PREFIX = "phone_classifier_"
PHONE_TRAIN_SEED = 42

# --- Phone-use training (docs/SPEC.md §2.4.1) ---
# The two class-directory names, in the order metrics/confusion matrices
# report them: negative first, positive second, so a confusion matrix reads
# top-left = correctly-not-phone and bottom-right = correctly-phone, the
# conventional binary layout. These are also the literal subdirectory names
# build_phone_dataset.py writes (data/training/phone_use/v{N}/train/true/,
# .../false/), which is what lets one string serve as both the on-disk path
# component and the metrics label.
PHONE_CLASS_NEGATIVE = "false"
PHONE_CLASS_POSITIVE = "true"
PHONE_CLASSES = [PHONE_CLASS_NEGATIVE, PHONE_CLASS_POSITIVE]

# Same off-the-shelf YOLO11 classification backbone the bike-type
# classifier fine-tunes from (BIKE_TYPE_CLASSIFIER_BASE_WEIGHTS) — the
# nano variant, deliberately: this runs once per crossing at
# clip-finalize time on CPU alongside everything else in the pipeline, and
# "is a phone visible" is a far easier discrimination than the 5-way
# bike taxonomy. Same file, so no second download.
PHONE_CLASSIFIER_BASE_WEIGHTS = str(MODELS_DIR / "yolo11n-cls.pt")

# Higher than BIKE_TYPE_TRAIN_EPOCHS (30) on purpose: the positive class
# here is small enough that each epoch sees very few genuinely distinct
# positive crossings, so it needs more passes to converge. Watch for
# overfitting instead of raising this further — with a rare class the
# failure mode is memorizing individual riders, which the grouped split
# (PHONE_VAL_RATIO) is what makes visible.
PHONE_TRAIN_EPOCHS = 40
PHONE_TRAIN_IMGSZ = 224

# Target negative:positive ratio in the TRAIN split after the training
# script's oversampling pass. 1.0 = fully balanced.
#
# Why oversampling and not class weights: ultralytics' classification loss
# is a bare mean-reduction F.cross_entropy with no per-class `weight=`
# argument (checked against 8.4.102), so there is no class-weight kwarg to
# hand to train(). The script instead stages a tree of symlinks into the
# dataset version and repeats minority-class links, which achieves the same
# effective reweighting with the tool as it actually exists.
#
# This works WITH the builder's PHONE_MAX_NEGATIVE_FRAME_RATIO cap, not
# instead of it: the cap first pulls a wild raw ratio (which could be 50:1)
# down to something sane, then this finishes the job. Oversampling from an
# uncapped ratio would mean duplicating each positive frame dozens of
# times, which is a lot of gradient steps over the same few pixels.
PHONE_TRAIN_TARGET_CLASS_RATIO = 1.0

# Ceiling on how many times any one training frame may be repeated by that
# oversampling pass. A backstop for the degenerate case (a handful of
# positives against the full capped negative set): past some point,
# repeating one frame teaches the classifier that specific rider rather
# than the behavior, and it's more honest to fall short of the target ratio
# and say so than to hit it by 30x-duplicating six images.
PHONE_TRAIN_MAX_OVERSAMPLE_FACTOR = 8

# Per-crossing probability at or above which the prefilled phone_flag is
# True (§2.4's decision threshold). Deliberately well above 0.5 — argmax
# would optimize accuracy, and §2.4 wants PRECISION: a missed phone-use
# crossing still gets caught and corrected at human review (§2.7.4) like
# any other row, whereas a wrongly-flagged one erodes trust in every
# flagged number the project publishes.
#
# PROVISIONAL (2026-07-31). The first per-crossing sweep — v1's aggregated
# phone_flag_prob against the reviewed labels, 595 crossings — measured
# P=.317/R=.765 at the old 0.7, vs P=.404/R=.676 at 0.9: nowhere near
# metrics.json's per-frame numbers (P=.558 at 0.7), which sweep a
# DIFFERENT quantity and must not be used to pick this value (§5.3). 0.9
# is the best-available reading today, but both numbers come from v1's
# own training video AND predate the crossing-window sampling change
# (§2.4), which shifts the aggregated-prob distribution. Re-read this off
# `python/training/sweep_phone_threshold.py` against held-out reviewed
# footage before trusting any flagged count.
PHONE_DECISION_THRESHOLD = 0.9

# Operating points the training script reports precision/recall/F1 at, into
# metrics.json's `threshold_sweep`, and the anchor points
# sweep_phone_threshold.py always includes. Costs nothing (every val
# probability is already computed for the main metrics) and turns picking
# PHONE_DECISION_THRESHOLD into reading a table. The 0.95/0.99 tail exists
# because the top-2-of-8 aggregate concentrates real positives near 1.0 —
# the first per-crossing sweep found the only precision-viable operating
# points above 0.9.
PHONE_THRESHOLD_SWEEP = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

# The precision floor sweep_phone_threshold.py's recommendation obeys:
# "highest recall whose precision is at least this" — §2.4's
# precision-first policy made mechanical. 0.9 as the default floor: at
# ~1-in-17 base-rate phone use, a flagged set that's 10% wrong is already
# at the edge of what a published count can carry; anything looser is a
# triage aid, not a statistic.
PHONE_SWEEP_MIN_PRECISION = 0.9

# --- Phone-use inference (docs/SPEC.md §2.4, §2.4.1) ---
# The window of footage, either side of the crossing frame, that phone-use
# judgment looks at (vision/phone_judgment.py). This is a POLICY value,
# not a tuning knob: §2.4 judges phone use AT THE MOMENT OF CROSSING — a
# rider who stops to use their phone before or after passing the line is
# doing something acceptable and must not be flagged, so frames outside
# this window are deliberately never shown to the classifier. ±1.0s was
# chosen against the first labelled dataset: 32 of its 34 positive
# crossings' reviewer marks fall inside ±1.0s of the crossing (33/34 at
# ±1.5s) — reviewers already treat "phone use" as an at-the-line
# observation, this just makes the pipeline agree with them.
PHONE_JUDGE_WINDOW_BEFORE_SEC = 1.0
PHONE_JUDGE_WINDOW_AFTER_SEC = 1.0

# How many frames vision/phone_judgment.py samples out of the crossing
# window above to judge one crossing. There are no reviewer marks at
# inference time (that's the whole point — the classifier is what produces
# the guess a reviewer then confirms), so these sample evenly across the
# window. More frames than the builder's PHONE_NEGATIVE_FRAMES_PER_CLIP on
# purpose: at build time a missed moment just means one fewer training
# image, whereas at inference a missed moment means a missed crossing, and
# the aggregation below needs enough frames for "several agree" to mean
# anything. (Was PHONE_INFERENCE_FRAMES_PER_CLIP until 2026-07-31 —
# renamed when judgment moved off the encoded clip onto the live buffer.)
PHONE_INFERENCE_FRAMES = 8

# How per-frame probabilities collapse into one per-crossing probability:
# take the K-th HIGHEST frame probability (K=2 -> "the second-most
# confident frame"), then compare that against PHONE_DECISION_THRESHOLD.
#
# Neither obvious choice works here. The MEAN dilutes true positives
# badly: phone use is momentary, so a real one may be clearly visible in
# only 2 of 8 sampled frames, and averaging in six frames of nothing drags
# a genuine detection below any useful threshold. The MAX is the opposite
# failure — a single spuriously confident frame (a hand near a face, a
# dark blob at the right spot) flags the whole crossing, which is exactly
# the precision loss §2.4 says to avoid. The K-th highest is the middle:
# it takes a momentary behavior seriously (2 frames is enough) while
# requiring corroboration, so one bad frame can't decide a crossing on
# its own.
PHONE_AGGREGATE_TOP_K = 2




# --- Rider (person-on-this-bike) matching --- (REMOVED 2026-07-29)
# RIDER_MATCH_MIN_IOU lived here: the minimum intersection-over-union a
# person box had to clear against a bike box to be accepted as "riding"
# it. That match existed only to produce a rider crop for the removed
# phone heuristic (docs/SPEC.md §2.4) — evidence crops and clips come from
# the BIKE box history instead (vision/clips.py), so nothing consumes
# person boxes anymore and the constant went with the match.
#
# Worth preserving the diagnosis in case anything ever needs rider matching
# again: ranking candidates by intersection-over-AREA-of-the-person-box is
# trivially gameable, because any small unrelated box fully contained
# inside a large bike box scores ~1.0. On busy sidewalk footage that
# produced a real, observed failure — a background pedestrian on their
# phone getting matched as "the rider" and flagged instead of the actual
# cyclist. IoU is the metric that fixes it: it requires the two boxes to
# agree in both size AND position, which a small swallowed box can't fake.
# A genuine rider realistically overlaps only ~50-85% of the bike's
# footprint (arms/legs/head stick out past its edges), which is what set
# the 0.3 floor.
