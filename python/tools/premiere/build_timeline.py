#!/usr/bin/env python3
"""
Build a Premiere-importable timeline of bike crossings where the rider was on a
phone or riding the wrong way.

WHY THIS SCRIPT EXISTS
----------------------
events.csv timecodes are relative to the six reframed 4K exports
(cycling-computer-vision_full-01 .. -06). Those six were cut in Insta360 Studio
out of ONE continuous 360 recording that the camera auto-split into two files:

    VID_20260719_140137_00_006.insv   43152 frames  (1798.000 s)
    VID_20260719_140137_00_007.insv   39823 frames  (1659.292 s)

To cut from the 360 source we need each event's time in 006/007, not in the
reframed exports. The offsets below were measured by normalized cross-correlation
of the audio tracks (16 kHz mono, coarse RMS envelope then raw-sample refine).

Every offset was verified with 5 probes spread across the full length of each
export. All 5 agreed to 0.000 frames, and the correlation peak was 0.97-0.99
against a runner-up of 0.00 -- so these are exact constants, not fits, and there
is no clock drift between the exports and the source.

An independent video check (per-frame luma-derivative correlation, which is noisy
because the reframed 4K view shows a different slice of the sphere than the raw
fisheye) agreed to within ~1.6 frames. Residual uncertainty is therefore <= ~2
frames; use --nudge to shift everything if you find it consistently off.

WHAT IT LINKS TO
----------------
By default the timeline points straight at the original .insv files, which
Premiere can import via the Insta360 plugin. That is the safest option: the
.insv files ARE the reference, so their frame counts can't drift the way a
re-export can, and you keep full 360 reframing per event.

If you'd rather cut against equirectangular exports from Insta360 Studio,
pass --src006 / --src007. Export with NO reframing, NO trimming, same 24 fps --
the script checks frame counts against the originals and warns if a trim
slipped in, because that would shift every timecode in the file.

USAGE
-----
    python3 python/tools/premiere/build_timeline.py          # uses the .insv

    # only the riders who were BOTH going the wrong way AND on a phone
    ... --only phone_and_wrong

    # against equirect exports instead
    ... --src006 /path/to/006_equirect.mp4 --src007 /path/to/007_equirect.mp4

    # longer handles
    ... --pre 4 --post 4

Outputs into data/output/premiere/:
    crossings.xml            two sequences (phone, wrong-way) -- import into Premiere
    crossings_timecode.csv   every event with its source file + timecode
    phone.edl / wrong_way.edl   fallback if the XML ever misbehaves

With --only phone_and_wrong the stem changes to phone_and_wrong.* so the two
kinds of build never overwrite each other.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

FPS = 24  # both the source .insv and the six exports are exactly 24/1

# ---------------------------------------------------------------------------
# Calibration: start of each reframed export, in seconds, on the source timeline.
# Measured by audio cross-correlation -- see module docstring.
#
# full-04 straddles the 006/007 file break, so it carries two mappings; the
# resolver below picks whichever file fully contains the requested window.
# ---------------------------------------------------------------------------
CALIBRATION: dict[str, list[tuple[str, float]]] = {
    "cycling-computer-vision_full-01": [("006", 2.9424)],
    "cycling-computer-vision_full-02": [("006", 639.2730)],
    "cycling-computer-vision_full-03": [("006", 1213.2037)],
    "cycling-computer-vision_full-04": [("006", 1788.3717), ("007", -9.4950)],
    "cycling-computer-vision_full-05": [("007", 590.5690)],
    "cycling-computer-vision_full-06": [("007", 1202.1104)],
}

# Authoritative frame counts of the original .insv files.
SOURCE_FRAMES = {"006": 43152, "007": 39823}

SOURCE_LABEL = {
    "006": "VID_20260719_140137_00_006",
    "007": "VID_20260719_140137_00_007",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def timecode(frames: int, fps: int = FPS) -> str:
    """Non-drop HH:MM:SS:FF."""
    frames = max(0, int(frames))
    f = frames % fps
    s = (frames // fps) % 60
    m = (frames // (fps * 60)) % 60
    h = frames // (fps * 3600)
    return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"


def ffprobe(path: str) -> dict | None:
    def probe(kind: str, fields: str) -> list:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", kind,
             "-show_entries", f"stream={fields}", "-of", "json", path],
            capture_output=True, text=True, check=True).stdout
        return json.loads(out).get("streams", [])

    try:
        st = probe("v:0", "width,height,nb_frames,r_frame_rate,duration")[0]
        aud = probe("a:0", "channels")
        return {
            "width": int(st.get("width", 0)),
            "height": int(st.get("height", 0)),
            "nb_frames": int(st["nb_frames"]) if st.get("nb_frames", "N/A").isdigit() else None,
            "rate": st.get("r_frame_rate"),
            "duration": float(st["duration"]) if st.get("duration") else None,
            "channels": int(aud[0].get("channels", 2)) if aud else 0,
        }
    except Exception:
        return None


@dataclass
class Event:
    event_id: str
    export: str          # cycling-computer-vision_full-0X
    local_frame: int     # crossing frame within that export
    phone: bool
    wrong_way: bool
    bike_type: str
    src: str = ""        # "006" / "007"
    src_in: int = 0      # window in-point, frames into the source file
    src_out: int = 0
    src_cross: int = 0   # the crossing itself, frames into the source file
    note: str = ""

    @property
    def reasons(self) -> str:
        r = []
        if self.phone:
            r.append("phone")
        if self.wrong_way:
            r.append("wrong-way")
        return "+".join(r)


def resolve(ev: Event, pre_f: int, post_f: int, nudge: float) -> bool:
    """Place ev's window on the source timeline. False if it can't be placed."""
    candidates = CALIBRATION.get(ev.export)
    if not candidates:
        ev.note = "unknown export"
        return False

    best = None
    for src, off_s in candidates:
        cross = ev.local_frame + off_s * FPS + nudge
        a, b = cross - pre_f, cross + post_f
        total = SOURCE_FRAMES[src]
        if 0 <= a and b <= total:                      # window fits entirely
            best = (src, cross, a, b, "")
            break
        if best is None:                               # remember a clamped fallback
            ca, cb = max(0.0, a), min(float(total), b)
            if cb - ca > 0:
                best = (src, cross, ca, cb, "clamped to file bounds")

    if best is None:
        ev.note = "outside source bounds"
        return False

    src, cross, a, b, note = best
    ev.src, ev.src_cross = src, int(round(cross))
    ev.src_in, ev.src_out = int(round(a)), int(round(b))
    ev.note = note
    return True


def load_events(path: str, want_phone: bool, want_wrong: bool,
                counts: dict | None = None, require_both: bool = False) -> list[Event]:
    """Select qualifying events.

    Both tests are POSITIVE matches, deliberately. In the reviewed events.csv a
    blank `direction` means "reviewed, not confirmed wrong-way" -- 105 rows look
    like that. Testing `direction != 'correct'` would sweep every one of them in.

    require_both narrows to the intersection: on a phone AND riding the wrong
    way, rather than the union the other modes produce.
    """
    events: list[Event] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            direction = row["direction"].strip().lower()
            phone = row["phone_flag"].strip().lower() == "true"
            wrong = direction == "wrong"
            if counts is not None:
                counts[direction or "<blank>"] = counts.get(direction or "<blank>", 0) + 1
            if require_both:
                if not (phone and wrong):
                    continue
            elif not ((phone and want_phone) or (wrong and want_wrong)):
                continue
            events.append(Event(
                event_id=row["event_id"],
                export=row["video_source"].strip(),
                local_frame=int(row["crossed_frame"]),
                phone=phone,
                wrong_way=wrong,
                bike_type=row.get("bike_type", "") or "",
            ))
    return events


# ---------------------------------------------------------------------------
# FCP7 XML (the format Premiere imports as a sequence)
# ---------------------------------------------------------------------------
def _rate(parent: ET.Element) -> None:
    r = ET.SubElement(parent, "rate")
    ET.SubElement(r, "timebase").text = str(FPS)
    ET.SubElement(r, "ntsc").text = "FALSE"


def _file_el(parent: ET.Element, src: str, info: dict, path: str, defined: set) -> ET.Element:
    fid = f"file-{src}"
    if fid in defined:
        return ET.SubElement(parent, "file", {"id": fid})
    defined.add(fid)
    fe = ET.SubElement(parent, "file", {"id": fid})
    ET.SubElement(fe, "name").text = os.path.basename(path)
    ET.SubElement(fe, "pathurl").text = "file://" + urllib.parse.quote(os.path.abspath(path))
    _rate(fe)
    ET.SubElement(fe, "duration").text = str(info["nb_frames"])
    tc = ET.SubElement(fe, "timecode")
    _rate(tc)
    ET.SubElement(tc, "string").text = "00:00:00:00"
    ET.SubElement(tc, "frame").text = "0"
    ET.SubElement(tc, "displayformat").text = "NDF"
    media = ET.SubElement(fe, "media")
    v = ET.SubElement(media, "video")
    sc = ET.SubElement(v, "samplecharacteristics")
    ET.SubElement(sc, "width").text = str(info["width"])
    ET.SubElement(sc, "height").text = str(info["height"])
    if info.get("has_audio"):
        a = ET.SubElement(media, "audio")
        ET.SubElement(a, "channelcount").text = str(info.get("channels") or 2)
    return fe


def build_sequence(root: ET.Element, name: str, events: list[Event],
                   files: dict[str, str], infos: dict[str, dict],
                   n_audio: int, seq_idx: int, raster: tuple[int, int]) -> None:
    seq = ET.SubElement(root, "sequence", {"id": f"seq-{seq_idx}"})
    ET.SubElement(seq, "name").text = name
    total = sum(e.src_out - e.src_in for e in events)
    ET.SubElement(seq, "duration").text = str(total)
    _rate(seq)
    tc = ET.SubElement(seq, "timecode")
    _rate(tc)
    ET.SubElement(tc, "string").text = "00:00:00:00"
    ET.SubElement(tc, "frame").text = "0"
    ET.SubElement(tc, "displayformat").text = "NDF"

    media = ET.SubElement(seq, "media")

    # --- video ---
    vid = ET.SubElement(media, "video")
    fmt = ET.SubElement(vid, "format")
    sc = ET.SubElement(fmt, "samplecharacteristics")
    _rate(sc)
    ET.SubElement(sc, "width").text = str(raster[0])
    ET.SubElement(sc, "height").text = str(raster[1])
    ET.SubElement(sc, "pixelaspectratio").text = "square"
    vtrack = ET.SubElement(vid, "track")

    atracks = []
    if n_audio:
        aud = ET.SubElement(media, "audio")
        afmt = ET.SubElement(aud, "format")
        asc = ET.SubElement(afmt, "samplecharacteristics")
        ET.SubElement(asc, "depth").text = "16"
        ET.SubElement(asc, "samplerate").text = "48000"
        for _ in range(n_audio):
            t = ET.SubElement(aud, "track")
            atracks.append(t)

    defined: set[str] = set()
    playhead = 0
    markers: list[tuple[int, Event]] = []

    for i, ev in enumerate(events, start=1):
        dur = ev.src_out - ev.src_in
        label = f"{ev.reasons} | {ev.event_id}"

        ci = ET.SubElement(vtrack, "clipitem", {"id": f"cv-{seq_idx}-{i}"})
        ET.SubElement(ci, "masterclipid").text = f"master-{ev.src}"
        ET.SubElement(ci, "name").text = label
        ET.SubElement(ci, "enabled").text = "TRUE"
        ET.SubElement(ci, "duration").text = str(infos[ev.src]["nb_frames"])
        _rate(ci)
        ET.SubElement(ci, "start").text = str(playhead)
        ET.SubElement(ci, "end").text = str(playhead + dur)
        ET.SubElement(ci, "in").text = str(ev.src_in)
        ET.SubElement(ci, "out").text = str(ev.src_out)
        _file_el(ci, ev.src, infos[ev.src], files[ev.src], defined)

        if atracks:
            for ch, at in enumerate(atracks, start=1):
                ac = ET.SubElement(at, "clipitem", {"id": f"ca-{seq_idx}-{i}-{ch}"})
                ET.SubElement(ac, "masterclipid").text = f"master-{ev.src}"
                ET.SubElement(ac, "name").text = label
                ET.SubElement(ac, "enabled").text = "TRUE"
                ET.SubElement(ac, "duration").text = str(infos[ev.src]["nb_frames"])
                _rate(ac)
                ET.SubElement(ac, "start").text = str(playhead)
                ET.SubElement(ac, "end").text = str(playhead + dur)
                ET.SubElement(ac, "in").text = str(ev.src_in)
                ET.SubElement(ac, "out").text = str(ev.src_out)
                ET.SubElement(ac, "file", {"id": f"file-{ev.src}"})
                st = ET.SubElement(ac, "sourcetrack")
                ET.SubElement(st, "mediatype").text = "audio"
                ET.SubElement(st, "trackindex").text = str(ch)
                lk = ET.SubElement(ac, "link")
                ET.SubElement(lk, "linkclipref").text = f"cv-{seq_idx}-{i}"
                for c2 in range(1, len(atracks) + 1):
                    lk2 = ET.SubElement(ac, "link")
                    ET.SubElement(lk2, "linkclipref").text = f"ca-{seq_idx}-{i}-{c2}"

        markers.append((playhead, ev))
        playhead += dur

    for at_frame, ev in markers:
        mk = ET.SubElement(seq, "marker")
        ET.SubElement(mk, "name").text = f"{ev.reasons} | {ev.event_id}"
        ET.SubElement(mk, "comment").text = (
            f"{SOURCE_LABEL[ev.src]} @ {timecode(ev.src_cross)} | "
            f"{ev.export} @ {timecode(ev.local_frame)} | {ev.bike_type}"
            + (f" | {ev.note}" if ev.note else "")
        )
        ET.SubElement(mk, "in").text = str(at_frame)
        ET.SubElement(mk, "out").text = "-1"


def write_xml(path: str, groups: list[tuple[str, list[Event]]],
              files: dict[str, str], infos: dict[str, dict],
              n_audio: int, raster: tuple[int, int]) -> None:
    root = ET.Element("xmeml", {"version": "4"})
    proj = ET.SubElement(root, "project")
    ET.SubElement(proj, "name").text = "cyclist_crossings"
    children = ET.SubElement(proj, "children")
    for idx, (name, evs) in enumerate(groups, start=1):
        if evs:
            build_sequence(children, name, evs, files, infos, n_audio, idx, raster)
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    with open(path, "w") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n')
        fh.write(body)


def write_edl(path: str, title: str, events: list[Event]) -> None:
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    playhead = 0
    for i, ev in enumerate(events, start=1):
        dur = ev.src_out - ev.src_in
        reel = f"SRC{ev.src}"
        lines.append(
            f"{i:03d}  {reel:<8s} V     C        "
            f"{timecode(ev.src_in)} {timecode(ev.src_out)} "
            f"{timecode(playhead)} {timecode(playhead + dur)}")
        lines.append(f"* FROM CLIP NAME: {SOURCE_LABEL[ev.src]}")
        lines.append(f"* COMMENT: {ev.reasons} {ev.event_id}")
        lines.append("")
        playhead += dur
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def write_csv(path: str, events: list[Event]) -> None:
    cols = ["event_id", "reasons", "bike_type", "export", "export_tc",
            "source_file", "source_tc_cross", "source_tc_in", "source_tc_out",
            "source_frame_in", "source_frame_out", "note"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for ev in events:
            w.writerow([
                ev.event_id, ev.reasons, ev.bike_type, ev.export,
                timecode(ev.local_frame), SOURCE_LABEL[ev.src],
                timecode(ev.src_cross), timecode(ev.src_in), timecode(ev.src_out),
                ev.src_in, ev.src_out, ev.note,
            ])


def extract_clips(events: list[Event], files: dict[str, str], outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    for i, ev in enumerate(events, start=1):
        dst = os.path.join(outdir, f"{ev.reasons.replace('+','_')}__{ev.event_id}.mp4")
        if os.path.exists(dst):
            continue
        ss = ev.src_in / FPS
        t = (ev.src_out - ev.src_in) / FPS
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{ss:.4f}",
               "-i", files[ev.src], "-t", f"{t:.4f}",
               "-c:v", "libx264", "-crf", "18", "-preset", "fast",
               "-c:a", "aac", "-b:a", "192k", dst]
        print(f"  [{i}/{len(events)}] {os.path.basename(dst)}")
        subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
def main() -> int:
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    ap = argparse.ArgumentParser(
        description="Build a Premiere timeline of phone / wrong-way bike crossings.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    # The .insv originals live with the v2 project, not in this repo.
    insv = os.path.abspath(os.path.join(
        repo, "..", "cyclists-computer-vision_v2", "footage/DCIM/Camera01"))
    # data/output/events.csv is now fully reviewed (all 595 rows review_status=
    # reviewed), so it is the default. The old data/output/backup/2026-07-30 copy
    # is gone.
    ap.add_argument("--events",
                    default=os.path.join(repo, "data/output/events.csv"))
    ap.add_argument("--src006", default=os.path.join(insv, f"{SOURCE_LABEL['006']}.insv"),
                    help="source for 006 (default: the original .insv)")
    ap.add_argument("--src007", default=os.path.join(insv, f"{SOURCE_LABEL['007']}.insv"),
                    help="source for 007 (default: the original .insv)")
    ap.add_argument("--out", default=os.path.join(repo, "data/output/premiere"))
    ap.add_argument("--raster", default="3840x2160",
                    help="sequence frame size, e.g. 3840x2160 or 'source' to use "
                         "the media's own dimensions (default: 3840x2160, the "
                         "usual delivery size when reframing 360 in Premiere)")
    ap.add_argument("--pre", type=float, default=2.5, help="seconds before crossing")
    ap.add_argument("--post", type=float, default=2.5, help="seconds after crossing")
    ap.add_argument("--nudge", type=float, default=0.0,
                    help="shift every window by N frames (+ = later); residual "
                         "alignment uncertainty is about 2 frames")
    ap.add_argument("--only", choices=["phone", "wrong", "both", "phone_and_wrong"],
                    default="both",
                    help="'both' = the union, as two separate sequences; "
                         "'phone_and_wrong' = the intersection, one sequence of "
                         "riders who were going the wrong way AND on a phone")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--extract", action="store_true",
                    help="also cut real .mp4 files with ffmpeg")
    ap.add_argument("--dry-run", action="store_true",
                    help="report the mapping without needing the exports")
    args = ap.parse_args()

    require_both = args.only == "phone_and_wrong"
    want_phone = args.only in ("phone", "both")
    want_wrong = args.only in ("wrong", "both")

    dir_counts: dict[str, int] = {}
    events = load_events(args.events, want_phone, want_wrong, dir_counts, require_both)
    if not events:
        print("No matching events.", file=sys.stderr)
        return 1

    print(f"events file            : {args.events}")
    print(f"  direction values     : "
          + ", ".join(f"{k}={v}" for k, v in sorted(dir_counts.items())))
    unknown = {k: v for k, v in dir_counts.items() if k not in ("correct", "wrong", "<blank>")}
    if unknown:
        print(f"  NOTE unrecognised direction values, treated as not-wrong: {unknown}")

    pre_f, post_f = round(args.pre * FPS), round(args.post * FPS)
    placed, dropped = [], []
    for ev in events:
        (placed if resolve(ev, pre_f, post_f, args.nudge) else dropped).append(ev)
    placed.sort(key=lambda e: (e.src, e.src_in))

    print(f"events matching filter : {len(events)}")
    print(f"  placed on source     : {len(placed)}")
    if dropped:
        print(f"  DROPPED              : {len(dropped)}")
        for ev in dropped:
            print(f"     {ev.event_id}: {ev.note}")
    clamped = [e for e in placed if e.note]
    if clamped:
        print(f"  clamped at file edge : {len(clamped)}")
        for ev in clamped:
            print(f"     {ev.event_id}: {ev.note}")
    for s in ("006", "007"):
        n = sum(1 for e in placed if e.src == s)
        print(f"  -> {SOURCE_LABEL[s]}: {n}")

    win = (pre_f + post_f) / FPS
    if require_both:
        groups = [("phone_and_wrong", placed)]
        print(f"  phone AND wrong-way  : {len(placed)}")
    else:
        phone = [e for e in placed if e.phone] if want_phone else []
        wrong = [e for e in placed if e.wrong_way] if want_wrong else []
        groups = [("phone", phone), ("wrong_way", wrong)]
        print(f"  phone sequence       : {len(phone)}")
        print(f"  wrong-way sequence   : {len(wrong)}")
        both = sum(1 for e in placed if e.phone and e.wrong_way)
        if both:
            print(f"  (in both sequences)  : {both}")
    print(f"window per event       : {win:.2f}s  ("
          + ", ".join(f"{n} {len(g)*win/60:.1f} min" for n, g in groups) + ")")

    os.makedirs(args.out, exist_ok=True)

    # Distinct stem so an intersection build never clobbers a union build.
    stem = "phone_and_wrong" if require_both else "crossings"

    if args.dry_run:
        write_csv(os.path.join(args.out, f"{stem}_timecode.csv"), placed)
        print(f"\nDry run. Wrote {os.path.join(args.out, stem + '_timecode.csv')}")
        print("Re-run with --src006/--src007 once the equirect exports exist.")
        return 0

    files = {"006": args.src006, "007": args.src007}
    infos: dict[str, dict] = {}
    ok = True
    for s, p in files.items():
        if not os.path.exists(p):
            print(f"missing: {p}", file=sys.stderr)
            return 2
        info = ffprobe(p)
        if not info:
            print(f"ffprobe failed on {p}", file=sys.stderr)
            return 2
        info["has_audio"] = not args.no_audio and info.get("channels", 0) > 0
        if not info.get("nb_frames"):
            info["nb_frames"] = SOURCE_FRAMES[s]
        infos[s] = info
        exp = SOURCE_FRAMES[s]
        delta = info["nb_frames"] - exp
        flag = "OK" if abs(delta) <= 2 else "MISMATCH"
        if abs(delta) > 2:
            ok = False
        print(f"\n{os.path.basename(p)}: {info['width']}x{info['height']} "
              f"@{info['rate']}, {info['nb_frames']} frames "
              f"(expected {exp}, delta {delta:+d}) [{flag}]")

    if not ok:
        print("\nWARNING: a source's length does not match the original .insv.\n"
              "         If this is an Insta360 Studio export, re-export with no\n"
              "         trim -- otherwise every timecode in that file is shifted.",
              file=sys.stderr)

    if args.raster.lower() == "source":
        ref = infos["006"]
        raster = (ref["width"], ref["height"])
    else:
        try:
            w, h = args.raster.lower().split("x")
            raster = (int(w), int(h))
        except ValueError:
            print(f"bad --raster {args.raster!r}; expected WxH or 'source'", file=sys.stderr)
            return 2
    print(f"sequence raster        : {raster[0]}x{raster[1]}")

    n_audio = 0 if args.no_audio else min(2, max(i.get("channels", 0) for i in infos.values()))

    write_csv(os.path.join(args.out, f"{stem}_timecode.csv"), placed)
    write_xml(os.path.join(args.out, f"{stem}.xml"), groups, files, infos,
              n_audio=n_audio, raster=raster)
    for name, evs in groups:
        if evs:
            write_edl(os.path.join(args.out, f"{name}.edl"), name, evs)

    print(f"\nWrote into {args.out}:")
    print(f"  {stem}.xml           <- File > Import in Premiere")
    print(f"  {stem}_timecode.csv")
    print("  " + " / ".join(f"{n}.edl" for n, g in groups if g))

    if args.extract:
        if any(p.lower().endswith(".insv") for p in files.values()):
            print("\nSkipping --extract: ffmpeg would cut the raw unstitched fisheye\n"
                  "  out of the .insv, which isn't useful footage. Reframe in\n"
                  "  Premiere instead, or point --src006/--src007 at equirect exports.",
                  file=sys.stderr)
        else:
            print("\nCutting clips with ffmpeg...")
            extract_clips(placed, files, os.path.join(args.out, "clips"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
