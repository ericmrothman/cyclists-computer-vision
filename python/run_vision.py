"""Cyclist tripwire / wrong-way / phone-usage detection pipeline —
Phase 2 unified-detection variant (see docs/SPEC.md §2.2), now also
carrying Phase 4's generalized N-tripline engine (§2.3).

Same orchestration shape as previous versions, with two structural swaps:

- vision.detection.UnifiedDetector (instead of vision.tripwire.
  SupervisionBikeTracker.parse_detections + apply_coasting, and instead
  of two separate model.predict()/model.track() calls) — ONE
  model.predict() call per frame across person + every bike-candidate
  class, followed by a deliberate, bike-candidate-only merge pass that
  runs BEFORE track IDs are assigned, then sv.ByteTrack for persistent
  IDs. See vision/detection.py's module docstring for the full
  before/after rationale — this is what structurally fixes bug #2 (one
  physical bike double-counted as two different bike_ids) rather than
  relying on agnostic_nms + a tripwire-level dedup fallback.

- vision.triplines.TriplineSet, built from a camera profile JSON (see
  vision/camera_profile.py) via `--profile`, instead of
  `vision.tripwire.SupervisionBikeTracker`'s two hardcoded tripwires
  (`evaluate_crossings`/`evaluate_crossings_2`). Any number of tripwires,
  each independently configured with a `rule` (bidirectional /
  counting_only / unconditional_wrong_side) — see vision/triplines.py's
  module docstring for the full semantics. `--profile` defaults to
  `data/camera_profiles/default.json`, which reproduces the exact two
  hardcoded lines this file used before this change (see that file's own
  comment).

Everything else — vision.events.EventLogger, vision.overlay,
vision.checkpoint, vision.video_writer — is used completely unchanged.
Those modules have nothing to do with how detection/tracking or tripwire
evaluation happens upstream of them.

This file acts as the primary entry point to be
validated (crossing counts / directions / phone-flags / duplicate-bike
counts specifically). Phase 4's TriplineSet was validated using
`data/camera_profiles/default.json`, which encodes the identical two
lines/rules — see that file's comment.

Phone use is judged AT THE CROSSING (2026-07-31, docs/SPEC.md §2.4) by a
trained image classifier over rider crops gathered from the live frame
buffer across a ~1s window around the crossing frame — see
vision/phone_judgment.py. The old pose-geometry heuristic (a second pose
model per rider per frame, a phone-object probe on a rider crop, and a
five-tier persistence gate) was removed wholesale on 2026-07-29; an
interim design then judged each crossing's finished evidence clip from
EventLogger.attach_clip, which both judged the wrong thing (the whole
6s clip, so a rider who STOPPED to phone after crossing could be
flagged) and ran too late to ever be visible on the overlay — see
phone_judgment.py's docstring for the full rationale. If no classifier
version is trained yet, `phone_flag` is whatever a human reviewer sets
it to (§2.7.3); this pipeline leaves it False.

IMPORTANT architectural note (see vision/detection.py for the full
rationale): BOTH persons and bikes are detected+tracked in the SAME
`UnifiedDetector.detect()` call. Nothing downstream consumes the person
boxes anymore — the rider-crop path they fed existed only for the removed
phone heuristic, and evidence crops/clips come from the BIKE box history
(see vision/clips.py) — but persons are still detected, because they come
out of the same single model.predict() call at no extra cost and the merge
pass that replaces agnostic_nms is scoped to bike-candidate classes only,
so their presence can never suppress/be suppressed by a bike box the way
pooled agnostic NMS could.
"""

import argparse
from collections import defaultdict, deque

import cv2
from pathlib import Path
from tqdm import tqdm

from ultralytics import YOLO

from vision import config, overlay
from vision.bike_type_classifier import BikeTypeClassifier
from vision.phone_classifier import PhoneClassifier
from vision.phone_judgment import PhoneCrossingJudge
from vision.camera_profile import load_profile
from vision.checkpoint import write_checkpoint, clear_checkpoint

from vision.clips import ClipManager
from vision.rider_crops import RiderFrameBuffer
from vision.debug_detections import RawDetectionLogger
from vision.detection import UnifiedDetector
from vision.device import select_device
from vision.events import EventLogger, reset_video_source_outputs

from vision.preview import write_preview_frame
from vision.triplines import TriplineSet

from vision.video_writer import SegmentedVideoWriter



# Distinct colors per tripline rule, purely for the debug overlay — lets
# a viewer tell at a glance which lines are "just counting"/bidirectional
# (magenta) vs. an unconditional wrong-way trap (red), without needing to
# open the profile JSON.
_LINE_COLOR_BY_RULE = {
    "bidirectional": (255, 0, 255),
    "counting_only": (255, 0, 255),
    "unconditional_wrong_side": (0, 0, 255),
}



def process_video(
    input_path,
    output_path,
    save_data=True,
    save_crops=True,
    save_thumbs=True,
    data_dir="data",
    start_frame=0,
    device=None,
    imgsz=None,
    debug_detections=False,
    merge_iou_threshold=None,
    segment_seconds=None,
    stitch_segments=True,
    profile_path=None,
    save_clips=True,
    save_preview=True,
    classify_bike_type=True,
    bike_type_weights=None,
    classify_phone_use=True,
    phone_weights=None,
):




    imgsz = imgsz or config.UNIFIED_DETECTION_IMGSZ
    merge_iou_threshold = (
        config.BIKE_MERGE_IOU_THRESHOLD if merge_iou_threshold is None else merge_iou_threshold
    )

    # Ultralytics auto-detects/uses a CUDA GPU on its own, but NOT Apple's
    # MPS backend — without this, an Apple Silicon Mac would silently run
    # everything on CPU. See vision/device.py; one .to(device) call per
    # model is enough, every downstream .predict() call picks it up
    # automatically.
    device = select_device(device)
    print(
        f"Using inference device: {device}, imgsz: {imgsz}, "
        f"bike_merge_iou_threshold: {merge_iou_threshold}"
    )

    # One detection model, one predict() call per frame, covering person +
    # every bike-candidate class (see vision/detection.py). There used to be
    # a SECOND model loaded here — a pose model, run once per rider per
    # frame purely to feed the removed phone heuristic — plus a third
    # predict() call inside that heuristic probing a rider crop for phone
    # objects. Both are gone as of 2026-07-29 (docs/SPEC.md §2.4); phone use
    # is judged from the finished evidence clip instead.
    detection_model = YOLO(config.DETECTION_MODEL_WEIGHTS)
    detection_model.to(device)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_stem = Path(input_path).stem

    # A from-scratch run (--start-frame 0, the default) always REPLACES
    # any prior run's events.csv rows/crops/thumbs/clips/preview/debug-log
    # for this exact video, rather than appending alongside them. Without
    # this, re-processing the same video (e.g. after tuning a camera
    # profile in the profile editor) leaves the same physical bike logged
    # TWICE — once under its old track_id/line name from the earlier run,
    # once under a new track_id/line name from this run — a silent
    # double-count (see vision/events.py's reset_video_source_outputs
    # docstring for the full 2026-07-26 diagnosis). Deliberately gated on
    # start_frame == 0: a RESUME (--start-frame N > 0) must never purge
    # anything, since that would delete events already written earlier
    # in this SAME run, not a prior one.
    if save_data and start_frame == 0:
        removed = reset_video_source_outputs(data_dir, video_stem)
        if removed:
            print(
                f"Fresh run: cleared {removed} prior event row(s) + artifacts "
                f"for '{video_stem}' from an earlier run before starting."
            )

    frame_count = 0
    if start_frame > 0:

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_count = start_frame

        output_path_obj = Path(output_path)
        output_path = str(
            output_path_obj.with_name(f"{output_path_obj.stem}_resume{start_frame}{output_path_obj.suffix}")
        )
        print(f"Resuming from frame {start_frame} (of {total_frames}). "
              f"Output video for this segment will be written to {output_path}")

    # Output path may point at a directory (e.g. data/output/video/) that
    # doesn't exist yet — cv2.VideoWriter fails silently (no error, just
    # never writes anything) if its parent dir is missing, so create it
    # up front rather than debugging a mysterious empty/zero-byte output.
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # SegmentedVideoWriter (see vision/video_writer.py) rotates to a fresh
    # mp4 segment every N seconds of output, cleanly closing each one the
    # instant it's full — this bounds how much footage a mid-run crash
    # can cost to at most the one currently-open segment, instead of the
    # entire run. segment_seconds<=0 reverts to a single-file writer.
    segment_seconds = (
        config.OUTPUT_VIDEO_SEGMENT_SECONDS if segment_seconds is None else segment_seconds
    )
    writer = SegmentedVideoWriter(
        output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height), segment_seconds,
    )

    # --- Phase 4: camera-profile-driven tripline engine (docs/SPEC.md
    # §2.3, §2.6) — replaces the old hardcoded TRIPWIRE_X/TRIPWIRE_2_*
    # constants + tripwire.SupervisionBikeTracker's two-line crossing
    # logic. `--profile` defaults to config.DEFAULT_CAMERA_PROFILE_PATH,
    # which reproduces those exact two hardcoded lines — see that file's
    # own comment for the mapping.
    profile_path = profile_path or config.DEFAULT_CAMERA_PROFILE_PATH
    profile = load_profile(profile_path)
    triplines = TriplineSet(profile, width, height)
    print(f"Loaded camera profile from {profile_path}: {[l.name for l in triplines.lines]}")

    # UnifiedDetector owns detection + the bike-candidate merge pass +
    # track-ID assignment + coasting (see vision/detection.py) — the
    # Phase 2 replacement for the old parse_detections/apply_coasting
    # split-call design.
    detector = UnifiedDetector(width, height, merge_iou_threshold=merge_iou_threshold)

    checkpoint_path = None
    if save_data:
        data_root = Path(data_dir)
        checkpoint_path = data_root / f"{video_stem}.checkpoint.json"
        data_root.mkdir(parents=True, exist_ok=True)

    # --- Phase 8: live batch-run preview (docs/SPEC.md §2.8.2) ---
    # Independent of save_data/checkpoint_path above — the preview is a
    # read-only convenience for watching a run from the browser (see
    # python/tools/run_launcher/), so it still writes even in a
    # --no-save-data diagnostic run. One fixed path per (data_dir,
    # video_stem), overwritten in place every PREVIEW_EVERY_FRAMES frames
    # (see vision/preview.py's write_preview_frame).
    preview_path = None
    if save_preview:
        preview_path = Path(data_dir) / config.PREVIEW_DIRNAME / f"{video_stem}_latest.jpg"


    # Per-bike_id position history, used for crop/thumbnail
    # frame-selection (see vision/events.py), for clip cropping (see
    # vision/clips.py), AND for phone-judgment cropping (see
    # vision/phone_judgment.py) — owned directly here now rather than
    # borrowed from tripwire.SupervisionBikeTracker, since that class is
    # no longer constructed at all in this pipeline. Sized to cover
    # whichever consumer needs the LONGEST window — clips.py's capture
    # window (several seconds each side) is typically the largest, but
    # the others are kept in the max() so this stays correct even if the
    # config values ever change relative to each other.
    bike_box_history_maxlen = max(
        config.FRAME_SELECT_WINDOW_BEFORE + config.FRAME_SELECT_WINDOW_AFTER + 10,
        int(round(config.CLIP_SECONDS_BEFORE * fps)) + int(round(config.CLIP_SECONDS_AFTER * fps)) + 10,
        int(round(config.PHONE_JUDGE_WINDOW_BEFORE_SEC * fps))
        + int(round(config.PHONE_JUDGE_WINDOW_AFTER_SEC * fps)) + 10,
    )
    bike_box_history = defaultdict(lambda: deque(maxlen=bike_box_history_maxlen))

    # --- Phase 6: bike-type classifier inference integration
    # (docs/SPEC.md §2.5.6) --- Loads whichever trained version is most
    # recent (see vision/bike_type_classifier.py) unless explicitly
    # disabled or pointed at a specific weights file. `bike_type_clf`
    # stays None (never raises) if no trained version exists yet at all
    # — EventLogger already treats None as "no classifier wired in,"
    # exactly today's pre-§2.5.6 behavior, so this is safe to leave on
    # by default even before the first model has ever been trained.
    bike_type_clf = None
    if classify_bike_type:
        if bike_type_weights:
            bike_type_clf = BikeTypeClassifier(
                weights_path=bike_type_weights, version_name=Path(bike_type_weights).parent.name,
            )
        else:
            bike_type_clf = BikeTypeClassifier.load_latest()
        if bike_type_clf is None:
            print("No trained bike-type classifier found yet — bike_type will stay blank this run.")
        else:
            print(f"Using bike-type classifier: {bike_type_clf.version_name}")

    # --- Phase 7: phone-use classifier inference integration
    # (docs/SPEC.md §2.4, §2.4.1) --- Same load-latest-or-None contract as
    # the bike-type classifier above, so this is safe to leave on by
    # default before any version has ever been trained. Judgment happens
    # AT THE CROSSING, from the live frame buffer, via PhoneCrossingJudge
    # below (2026-07-31 redesign — see vision/phone_judgment.py for why it
    # no longer waits for the finished evidence clip).
    phone_clf = None
    if classify_phone_use:
        if phone_weights:
            phone_clf = PhoneClassifier(
                weights_path=phone_weights, version_name=Path(phone_weights).parent.name,
            )
        else:
            phone_clf = PhoneClassifier.load_latest()
        if phone_clf is None:
            print("No trained phone-use classifier found yet — phone_flag will stay blank this run.")
        else:
            print(
                f"Using phone-use classifier: {phone_clf.version_name} "
                f"(threshold {phone_clf.threshold})"
            )

    event_logger = EventLogger(
        video_stem, fps, width, height, bike_box_history,
        save_data=save_data, save_crops=save_crops, save_thumbs=save_thumbs, data_dir=data_dir,
        bike_type_classifier=bike_type_clf,
    )

    # --- Shared downscaled rider-frame buffer (vision/rider_crops.py) ---
    # Owned HERE, not by ClipManager, because it has two independent
    # consumers now: evidence-clip encoding (§2.7.1) and phone judgment at
    # the crossing (§2.4). Sized to the LONGEST window any active consumer
    # needs — and to 0 (a true no-op buffer) when neither is active, so a
    # clips-off, classifier-less diagnostic run pays nothing for it.
    clip_window_frames = (
        int(round((config.CLIP_SECONDS_BEFORE + config.CLIP_SECONDS_AFTER) * fps))
        if save_clips else 0
    )
    phone_window_frames = (
        int(round((config.PHONE_JUDGE_WINDOW_BEFORE_SEC + config.PHONE_JUDGE_WINDOW_AFTER_SEC) * fps))
        if phone_clf is not None else 0
    )
    rider_frame_buffer = RiderFrameBuffer(
        width, height, window_frames=max(clip_window_frames, phone_window_frames),
    )

    # --- Phase 7 (cont.): the judge itself. None when no classifier is
    # available, same as clip_manager being inert when clips are off. Its
    # judgments are drained in the frame loop below and fed to
    # event_logger.apply_phone_prediction — the judge never touches CSV
    # state itself (same split as ClipManager/attach_clip).
    phone_judge = None
    if phone_clf is not None:
        phone_judge = PhoneCrossingJudge(
            fps, rider_frame_buffer, bike_box_history, phone_clf,
        )

    # --- Phase 5/10: evidence clips + per-crossing review (docs/SPEC.md
    # §2.7) --- EVERY tripline-claimed crossing gets exactly one clip now
    # (2026-07-25 redesign) — there is no separate review_queue.csv/
    # ReviewQueueLogger anymore; the review tool reads/writes events.csv
    # directly (see python/tools/review_tool/app.py).
    clip_manager = ClipManager(
        video_stem, fps, width, height, bike_box_history, rider_frame_buffer,
        data_dir=data_dir, save_clips=save_clips,
    )






    # --- Optional raw-detection diagnostic logging (see
    # vision/debug_detections.py) — completely separate from the
    # tracking pipeline above; only runs an extra low-confidence
    # detect-only pass and logs it to CSV when explicitly requested. Never
    # affects tracker state, tripwire crossings, or CSV/crop output.
    debug_logger = None
    if debug_detections:
        debug_logger = RawDetectionLogger(
            video_stem, data_dir, detection_model.names, config.TRACK_CLASSES,
        )

    unique_rider_ids = set()
    wrong_way_riders = set()
    # Counts crossings the trained classifier has actually flagged
    # (docs/SPEC.md §2.4, Phase 7) — fed by _drain_phone_judgments below,
    # the single place a judgment enters this run's state. Judgments land
    # ~PHONE_JUDGE_WINDOW_AFTER_SEC (about a second) after each crossing,
    # so this counter runs just slightly behind the rider/wrong-way ones
    # beside it on the HUD — not the multi-second clip-encode lag it had
    # when judgment waited for the finished evidence clip. Reads 0 for a
    # whole run if no classifier version is trained yet.
    unique_phone_users = set()


    def _drain_phone_judgments(judgments):
        """Feed PhoneCrossingJudge's finished judgments into EventLogger
        (the sole owner of phone_flag state, docs/SPEC.md §2.4) and the
        HUD counter. Factored out since this needs calling both every
        frame and once more at shutdown for crossings whose window was
        still open when the video ended (see finally: below).
        apply_phone_prediction's None-contract makes passing failed
        judgments through here safe — they leave the row untouched."""
        for bike_id, flag, prob, source in judgments:
            event_logger.apply_phone_prediction(bike_id, flag, prob, source)
            if event_logger.is_phone_flagged(bike_id):
                unique_phone_users.add(bike_id)


    def _drain_ready_clips():
        """Hand every clip ClipManager just finished off to
        EventLogger.attach_clip — the sole Phase 5/10 consumer of a
        finalized clip now that review_queue.csv/ReviewQueueLogger are
        retired (docs/SPEC.md §2.7). Factored out since this needs
        calling both every frame (for clips whose capture window elapses
        mid-run) and once more at shutdown (for clips still pending when
        the video ends — see finally: below)."""
        for clip in clip_manager.pop_ready_clips():
            event_logger.attach_clip(clip["bike_id"], clip["clip_path"])



    pbar = tqdm(total=total_frames, initial=frame_count, desc="Processing Video (unified)", unit="frame")

    # The entire frame loop below is wrapped in try/except/finally so that
    # ANY exception raised mid-run (model error, OOM, Ctrl+C, etc.) still
    # cleanly releases the capture/writer and flushes whatever
    # events/crops are already in memory before propagating.
    interrupted = False
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame_count += 1
            annotated_frame = frame.copy()

            event_logger.add_frame(frame_count, frame)
            # One downscaled buffer, two consumers (clips + phone
            # judgment) — see rider_frame_buffer's construction above.
            rider_frame_buffer.add_frame(frame_count, frame)

            # Draw every tripline from the loaded profile — color keyed
            # to its rule (see _LINE_COLOR_BY_RULE above), same visual
            # pattern the old hardcoded main/corner lines used (magenta/
            # red) but generalized to however many lines the profile
            # defines.
            for line in triplines.lines:
                color = _LINE_COLOR_BY_RULE.get(line.rule, (255, 255, 255))
                cv2.line(annotated_frame, line.start, line.end, color, 2)


            # --- Phase 2 unified detection: ONE model.predict() call
            # across person + every bike-candidate class, the
            # bike-candidate-only merge pass, sv.ByteTrack track-ID
            # assignment, then coasting — all inside this single call.
            # See vision/detection.py's module docstring for the full
            # rationale of why this structurally replaces the previous separate
            # person/bike calls + agnostic_nms.
            # `persons` is unused — see the module docstring's architectural
            # note. They still come back from detect() because they're part
            # of the same single predict() call; the rider-crop path that
            # consumed them existed only for the removed phone heuristic.
            _persons, bikes = detector.detect(detection_model, frame, frame_count, imgsz=imgsz)

            if debug_logger is not None:
                # Separate model.predict() call (NOT part of the unified
                # detect() above) at a much lower confidence and with no
                # class filter — never touches tracker state, purely for
                # the CSV log. Left at stock per-class NMS on purpose —
                # this diagnostic pass exists specifically to surface the
                # raw per-class ambiguity, so collapsing it here would
                # hide the exact signal it's meant to show.
                raw_results = detection_model.predict(
                    frame, conf=config.DEBUG_DETECTIONS_CONF, imgsz=imgsz, verbose=False
                )
                debug_logger.log_frame(frame_count, raw_results)

            # --- Tripwire crossings (Phase 4: vision.triplines.
            # TriplineSet.evaluate — see that module's docstring). Every
            # line in the profile is evaluated every frame; a bike_id is
            # claimed exactly once, by whichever line's condition fires
            # first, in profile list order.
            newly_claimed = triplines.evaluate(bikes, frame_count)
            for bike_id, direction, line_name in newly_claimed:
                event_logger.maybe_queue_crossing(
                    bike_id, frame_count, direction or "", claimed_by_line=line_name
                )
                # Phase 5/10 (docs/SPEC.md §2.7): EVERY crossing gets
                # exactly one evidence clip now, not just algorithmically-
                # flagged ones (2026-07-25 redesign) — a human reviews
                # every crossing regardless of what the algorithm guessed
                # about direction/phone-use, so every crossing needs
                # footage to review it against. queue_clip is a no-op if
                # this bike_id was already queued (see clips.py's module
                # docstring), so this is safe to call unconditionally
                # even though a bike can only ever be claimed once anyway.
                clip_manager.queue_clip(bike_id, frame_count)
                # Phase 7 (docs/SPEC.md §2.4): EVERY crossing is also
                # queued for phone judgment — deliberately no direction
                # filter (a wrong-way rider using a phone is still a
                # phone user). The judge fires once the crossing window
                # (~1s) elapses; drained just below, before the overlay
                # pass.
                if phone_judge is not None:
                    phone_judge.queue(bike_id, frame_count)

            # --- Phase 7 (docs/SPEC.md §2.4): judge crossings whose
            # window has now fully elapsed — from the live frame buffer,
            # ~PHONE_JUDGE_WINDOW_AFTER_SEC after each crossing. Drained
            # BEFORE the overlay pass below on purpose: the rider is
            # typically still on screen at crossing+1s, so the PHONE chip
            # lights up on the very frame the judgment lands.
            if phone_judge is not None:
                _drain_phone_judgments(phone_judge.finalize_ready(frame_count))

            for bike_box, bike_id in bikes:
                bx1, by1, bx2, by2 = map(int, bike_box)

                if bike_id != -1:
                    bike_box_history[bike_id].append((frame_count, (bx1, by1, bx2, by2)))

                if bike_id != -1 and bike_id in triplines.claimed_ids:
                    unique_rider_ids.add(bike_id)

                    if triplines.direction_by_id.get(bike_id) == "wrong":
                        wrong_way_riders.add(bike_id)

                    if event_logger.is_phone_flagged(bike_id):
                        unique_phone_users.add(bike_id)


                # Box + ID tag both go through overlay.py, which owns every
                # colour and font size in this pipeline (see its docstring).
                # This used to hardcode the colour AND a fixed cv2 font scale
                # of 0.5 that never scaled with frame height, which is why the
                # IDs were unreadable on 4K footage.
                # Box + its label chips (ID, and a flag chip per condition) all
                # go through overlay.py, which owns every colour and font size
                # in this pipeline (see its docstring). This used to hardcode
                # the colour AND a fixed cv2 font scale of 0.5 that never scaled
                # with frame height, which is why the IDs were unreadable on 4K
                # footage; the wrong-way alert was also a separate big banner
                # that overlapped the ID tag.
                #
                # NOTE on the phone chip: judgment lands ~1s after the
                # crossing (the crossing window has to elapse first — see
                # the drain above), so the chip lights while the rider is
                # typically still on screen and stays lit as long as
                # they're tracked. This used to be near-dead code when
                # judgment waited for the encoded evidence clip (~3s +
                # encode time, past most riders' on-screen life) — fixed
                # by the 2026-07-31 §2.4 redesign.
                overlay.draw_bike_box(
                    annotated_frame, (bx1, by1, bx2, by2), bike_id,
                    wrong_way=bike_id in wrong_way_riders,
                    phone=event_logger.is_phone_flagged(bike_id),
                )

            event_logger.finalize_ready_crossings(frame_count)
            clip_manager.finalize_ready_clips(frame_count)
            _drain_ready_clips()


            if save_data and checkpoint_path is not None and frame_count % config.CHECKPOINT_EVERY == 0:
                write_checkpoint(checkpoint_path, video_stem, frame_count, total_frames, fps)

            # Top-left running-total counters (see overlay.draw_hud_panel).
            # This used to also carry a "SEALED BY" tier tally and a LIVE
            # SIGNALS spreadsheet of the phone heuristic's per-rider
            # internals, plus a burned-in panel of its live thresholds, all
            # gated behind --phone-debug — removed 2026-07-29 along with the
            # heuristic they existed to explain.
            overlay.draw_hud_panel(
                annotated_frame, len(unique_rider_ids), len(wrong_way_riders), len(unique_phone_users),
            )


            # --- Phase 8: live batch-run preview (docs/SPEC.md §2.8.2) ---

            # After the HUD counters so the preview looks exactly like the
            # final output video, not a partially-annotated frame. Cheap
            # (one small downscaled JPEG write) and best-effort — see
            # vision/preview.py; never allowed to interrupt the run.
            if preview_path is not None and frame_count % config.PREVIEW_EVERY_FRAMES == 0:
                write_preview_frame(
                    preview_path, annotated_frame,
                    scale=config.PREVIEW_SCALE, jpeg_quality=config.PREVIEW_JPEG_QUALITY,
                )

            writer.write(annotated_frame)
            pbar.update(1)

    except BaseException:
        # BaseException (not just Exception) so Ctrl+C (KeyboardInterrupt)
        # and SystemExit also get the friendly "here's what's on disk"
        # message below, not just genuine bugs/OOM errors.
        interrupted = True
        raise

    finally:
        pbar.close()
        cap.release()
        writer.release()

        if debug_logger is not None:
            debug_logger.close()

        event_logger.finalize_all_remaining()
        # The judge's and clip_manager's finalize + drain MUST both
        # happen BEFORE event_logger.reconcile_dirty_rows() —
        # apply_phone_prediction (inside _drain_phone_judgments) and
        # attach_clip (inside _drain_ready_clips) are what mark a row
        # dirty in the first place when a judgment/clip lands after that
        # bike's events.csv row was already written; reconciling first
        # would miss them. Crossings whose window was still open when
        # the video ended are judged on whatever frames were captured
        # (see PhoneCrossingJudge.finalize_all_remaining).
        if phone_judge is not None:
            _drain_phone_judgments(phone_judge.finalize_all_remaining())
        clip_manager.finalize_all_remaining()
        _drain_ready_clips()
        event_logger.reconcile_dirty_rows()



        if interrupted:
            print(
                f"\nRun interrupted at frame {frame_count} (of {total_frames}). "
                f"{len(writer.segment_paths)} segment(s) of already-processed "
                f"video left on disk, each independently playable, starting at "
                f"{writer.segment_paths[0]}. events.csv/crops already written "
                f"incrementally are intact. Re-run with --start-frame "
                f"{frame_count} to resume the rest."
            )

    final_output_path = writer.stitch(do_stitch=stitch_segments)

    if save_data:
        clear_checkpoint(checkpoint_path)

    print(f"Finished processing. Output saved to {final_output_path}")
    print(f"Total confirmed riders: {len(unique_rider_ids)}")
    print(f"Total wrong way riders: {len(wrong_way_riders)}")
    print(f"Total phone users: {len(unique_phone_users)}")


def build_parser():
    """Construct (but do not parse) the CLI argument parser.

    Split out from `_parse_args()` so other tools can introspect the flags
    this pipeline actually accepts without running it — see
    `python/tools/run_launcher/app.py` (docs/SPEC.md §2.8.3), which walks
    `parser._actions` to generate its form directly from this parser, so
    the launcher GUI can never drift out of sync with the flags below.
    Add/remove/change a flag here and the launcher picks it up automatically.
    """
    parser = argparse.ArgumentParser(
        description="Cyclist tripwire / wrong-way / phone-usage detection pipeline "
                    "(Phase 2 unified-detection variant — see run_vision.py docstring)."
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to the source video (e.g. "
             "data/input/video/to_process/my_video.mp4).",
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Path to write the annotated output video. Defaults to "
             "data/output/video/<input_stem>_tracked.mp4 (see "
             "config.OUTPUT_VIDEO_DIR) if not given.",
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Directory for events.csv, crops/thumbnails, and the checkpoint "
             "file. Defaults to data/output/ (see config.OUTPUT_DATA_DIR) if "
             "not given — the same tree the tracked video itself lands in.",
    )
    parser.add_argument(
        "--no-save-data", action="store_true",
        help="Skip writing events.csv/checkpoint entirely.",
    )
    parser.add_argument(
        "--no-save-crops", action="store_true",
        help="Skip saving full-res crop images for each crossing event.",
    )
    parser.add_argument(
        "--no-save-thumbs", action="store_true",
        help="Skip saving thumbnail images for each crossing event.",
    )
    parser.add_argument(
        "--no-save-clips", action="store_true",
        help="Skip generating evidence clips (data/output/clips/) for "
             "every tripline crossing — Phase 5/10 (docs/SPEC.md §2.7). "
             "events.csv/crops/thumbnails are unaffected either way "
             "(review_status will just have no clip to show for that row).",
    )


    parser.add_argument(
        "--debug-detections", action="store_true",
        help="Log EVERY raw detection (any class, any confidence above "
             "config.DEBUG_DETECTIONS_CONF) to "
             "<data-dir>/<video_stem>.debug_detections.csv. See "
             "vision/debug_detections.py. Roughly doubles per-frame "
             "detector cost — meant for a short diagnostic run, not full "
             "production batch runs.",
    )
    parser.add_argument(
        "--bike-merge-iou", type=float, default=None,
        help="Minimum IoU between two same-frame bike-candidate boxes "
             "(e.g. one scored 'bicycle', the other 'motorcycle') for "
             "them to be merged into one before a track ID is assigned. "
             "Defaults to config.BIKE_MERGE_IOU_THRESHOLD if not given — "
             "see vision/detection.py's merge_bike_candidates().",
    )
    parser.add_argument(
        "--start-frame", type=int, default=0,
        help="Resume a previously-crashed run starting after this frame "
             "number. Leave at 0 for a normal, from-scratch run.",
    )
    parser.add_argument(
        "--device", default=None,
        help="Inference device to force (e.g. 'mps', 'cuda', 'cpu'). "
             "Defaults to auto-detect: CUDA > MPS > CPU (see vision/device.py).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=None,
        help="Detection inference resolution (longest side, px). Defaults to "
             "config.UNIFIED_DETECTION_IMGSZ if not given.",
    )
    parser.add_argument(
        "--segment-seconds", type=int, default=None,
        help="Rotate the output video to a brand-new segment file every "
             "this many seconds. Defaults to config.OUTPUT_VIDEO_SEGMENT_SECONDS "
             "(60) if not given. Pass 0 to disable segmenting entirely.",
    )
    parser.add_argument(
        "--no-stitch", action="store_true",
        help="Skip the final ffmpeg concat step that stitches segments back "
             "into one continuous file at the --output path.",
    )
    parser.add_argument(
        "--profile", default=None,
        help="Path to a camera profile JSON (see vision/camera_profile.py) "
             "defining the tripline(s) to evaluate — Phase 4's generalized "
             "N-tripline engine (docs/SPEC.md §2.3). Defaults to "
             "data/camera_profiles/default.json (config."
             "DEFAULT_CAMERA_PROFILE_PATH) if not given, which reproduces "
             "the original two hardcoded tripwires.",
    )
    parser.add_argument(
        "--no-preview", action="store_true",
        help="Skip writing the live-preview JPEG "
             "(<data-dir>/_preview/<video_stem>_latest.jpg, overwritten "
             "every config.PREVIEW_EVERY_FRAMES frames) that the "
             "run-launcher's preview panel polls during a run — "
             "docs/SPEC.md §2.8.2. Purely a viewing convenience; has no "
             "effect on events.csv/crops/clips/the output video either way.",
    )
    parser.add_argument(
        "--no-bike-type-classify", action="store_true",
        help="Skip running the trained bike-type classifier (docs/SPEC.md "
             "§2.5.6) on each crossing's saved crop — bike_type/"
             "bike_type_source stay blank for a reviewer to fill in "
             "entirely by hand, same as before this feature existed.",
    )
    parser.add_argument(
        "--bike-type-weights", default=None,
        help="Path to a specific bike-type classifier weights.pt to use "
             "instead of auto-detecting the highest-numbered trained "
             "version under data/models/bike_type_classifier_v*/ (see "
             "vision/bike_type_classifier.py). Ignored if "
             "--no-bike-type-classify is set.",
    )
    parser.add_argument(
        "--no-phone-classify", action="store_true",
        help="Skip running the trained phone-use classifier (docs/SPEC.md "
             "§2.4) on each crossing's ~1s crossing window — phone_flag/"
             "phone_flag_prob/phone_flag_source stay blank for a reviewer to "
             "judge entirely by hand. Note this is the only phone-use "
             "detection there is now; the old pose-geometry heuristic was "
             "removed (§2.8.4).",
    )
    parser.add_argument(
        "--phone-weights", default=None,
        help="Path to a specific phone-use classifier weights.pt to use "
             "instead of auto-detecting the highest-numbered trained version "
             "under data/models/phone_classifier_v*/ (see "
             "vision/phone_classifier.py). Ignored if --no-phone-classify is "
             "set.",
    )
    return parser




def _parse_args():
    return build_parser().parse_args()



if __name__ == "__main__":
    args = _parse_args()

    input_path = args.input
    output_path = args.output
    if output_path is None:
        input_stem = Path(input_path).stem
        output_path = str(config.OUTPUT_VIDEO_DIR / f"{input_stem}_tracked.mp4")

    data_dir = args.data_dir or str(config.OUTPUT_DATA_DIR)

    process_video(
        input_path,
        output_path,
        save_data=not args.no_save_data,
        save_crops=not args.no_save_crops,
        save_thumbs=not args.no_save_thumbs,
        save_clips=not args.no_save_clips,
        data_dir=data_dir,
        start_frame=args.start_frame,
        device=args.device,
        imgsz=args.imgsz,
        debug_detections=args.debug_detections,
        merge_iou_threshold=args.bike_merge_iou,
        segment_seconds=args.segment_seconds,
        stitch_segments=not args.no_stitch,
        profile_path=args.profile,
        save_preview=not args.no_preview,
        classify_bike_type=not args.no_bike_type_classify,
        bike_type_weights=args.bike_type_weights,
        classify_phone_use=not args.no_phone_classify,
        phone_weights=args.phone_weights,
    )

