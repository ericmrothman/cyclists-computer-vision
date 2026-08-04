"""Crash-resilient segmented mp4 writer.

cv2.VideoWriter only produces a playable mp4 (finalizes the moov atom /
trailer) on a clean `.release()` call — if the process dies mid-run before
that call (uncaught exception, OOM kill, force-quit, power loss), the
ENTIRE output file is unplayable, not just whatever frames hadn't been
written yet.

SegmentedVideoWriter's whole purpose is bounding that blast radius: rather
than one VideoWriter open for the entire run, it rotates to a brand-new
segment file every `segment_seconds` of output video, cleanly
release()-ing each finished segment the instant it's full. Every segment
older than the currently-open one is a complete, independently playable
.mp4 on disk *while the run is still going* — a hard kill can cost at most
one in-progress segment's worth of footage, never the whole video.

On a normal, successful finish, `stitch()` concatenates all segments back
into one continuous file at the originally-requested output path via
`ffmpeg -f concat -c copy` (fast stream-copy, no re-encode — every segment
shares identical codec/fps/resolution by construction). The individual
segment files are left on disk afterward too, as a fallback.

Passing segment_seconds<=0 disables all of this and reverts to a single
VideoWriter writing directly to output_path.

Ported verbatim from the pre-rebuild codebase — spec.md says explicitly
to keep this as-is.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2


class SegmentedVideoWriter:
    def __init__(self, output_path, fourcc, fps, frame_size, segment_seconds):
        self.output_path = Path(output_path)
        self.fourcc = fourcc
        self.fps = fps
        self.frame_size = frame_size
        self.segment_seconds = segment_seconds
        self.frames_per_segment = (
            max(1, int(round(fps * segment_seconds)))
            if segment_seconds and segment_seconds > 0 else None
        )

        self.segment_index = 0
        self.frames_in_current_segment = 0
        self.segment_paths = []
        self.writer = None
        self._open_new_segment()

    @property
    def segmenting_enabled(self):
        return self.frames_per_segment is not None

    def _segment_path(self, index):
        if not self.segmenting_enabled:
            return self.output_path
        return self.output_path.with_name(
            f"{self.output_path.stem}_part{index:03d}{self.output_path.suffix}"
        )

    def _open_new_segment(self):
        path = self._segment_path(self.segment_index)
        self.writer = cv2.VideoWriter(str(path), self.fourcc, self.fps, self.frame_size)
        self.segment_paths.append(path)
        self.frames_in_current_segment = 0

    def write(self, frame):
        if self.segmenting_enabled and self.frames_in_current_segment >= self.frames_per_segment:
            self.writer.release()
            self.segment_index += 1
            self._open_new_segment()
        self.writer.write(frame)
        self.frames_in_current_segment += 1

    def release(self):
        """Cleanly close whichever segment is currently open. Safe to call
        from a `finally` block on both the success and exception paths."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def stitch(self, do_stitch=True):
        """Only meaningful after a fully successful run. Concatenates all
        segments into self.output_path via ffmpeg stream-copy. Returns
        the path the caller should report as "the" output video."""
        if not self.segmenting_enabled:
            return self.output_path

        if len(self.segment_paths) == 1:
            only_segment = self.segment_paths[0]
            if only_segment != self.output_path:
                only_segment.replace(self.output_path)
                self.segment_paths[0] = self.output_path
            return self.output_path

        if not do_stitch:
            print(
                f"Skipping stitch (--no-stitch) — {len(self.segment_paths)} "
                f"segment(s) left on disk, starting at {self.segment_paths[0]}"
            )
            return self.segment_paths[-1]

        if shutil.which("ffmpeg") is None:
            print(
                "ffmpeg not found on PATH — cannot stitch segments into "
                f"{self.output_path}. {len(self.segment_paths)} segment(s) "
                f"left on disk, starting at {self.segment_paths[0]}"
            )
            return self.segment_paths[-1]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as list_file:
            for seg_path in self.segment_paths:
                escaped = str(seg_path.resolve()).replace("'", "'\\''")
                list_file.write(f"file '{escaped}'\n")
            list_path = list_file.name

        stitched_tmp_path = self.output_path.with_name(
            f"{self.output_path.stem}_stitched_tmp{self.output_path.suffix}"
        )

        try:
            result = subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                    "-i", list_path, "-c", "copy", str(stitched_tmp_path),
                ],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                print(
                    f"ffmpeg concat failed (exit {result.returncode}) — "
                    f"leaving {len(self.segment_paths)} segment(s) on disk, "
                    f"starting at {self.segment_paths[0]}. ffmpeg stderr:\n"
                    f"{result.stderr}"
                )
                return self.segment_paths[-1]

            stitched_tmp_path.replace(self.output_path)
            print(f"Stitched {len(self.segment_paths)} segment(s) into {self.output_path}")
            return self.output_path
        finally:
            Path(list_path).unlink(missing_ok=True)
