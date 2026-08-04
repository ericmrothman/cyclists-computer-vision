"""Raw (pre-filter, pre-tracker) detection logging — diagnostic tool only.

`RawDetectionLogger` exists to answer one question when a bike goes
missing or flickers on/off screen: was it ever detected at all, at ANY
confidence, on ANY class — and if so, which class and how confident?

This is intentionally decoupled from the main tracking pipeline: it runs
its own extra `model.predict()` call at a much lower confidence threshold
than production tracking uses (see config.DEBUG_DETECTIONS_CONF), and logs
every box it sees to a CSV, regardless of class.

Also directly useful for spec.md §2.5.3's bike-type labeling
active-learning prioritization: cross-referencing this CSV lets the
labeling tool find tracks that flip-flopped between detector classes
during detection — the highest-value/most-ambiguous crops to label first.

Ported verbatim from the pre-rebuild codebase.
"""

import csv
from pathlib import Path


class RawDetectionLogger:
    """Logs every raw detection (any class, any confidence above
    config.DEBUG_DETECTIONS_CONF) for one video's processing run, plus
    whether that class is one of the ones production tracking actually
    keeps (config.TRACK_CLASSES).
    """

    FIELDNAMES = [
        "frame", "class_id", "class_name", "confidence",
        "x1", "y1", "x2", "y2", "is_tracked_class",
    ]

    def __init__(self, video_stem, data_dir, class_names, tracked_class_ids):
        self.class_names = class_names
        self.tracked_class_ids = set(tracked_class_ids)

        data_root = Path(data_dir)
        data_root.mkdir(parents=True, exist_ok=True)
        self.csv_path = data_root / f"{video_stem}.debug_detections.csv"

        self._file = open(self.csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()

        print(f"[debug-detections] Logging every raw detection to {self.csv_path}")

    def log_frame(self, frame_count, results):
        """`results` is the raw return value of a `model.predict(...)`
        call (list of one Results object) — NOT the `.track()` call used
        for real tracking, so this never touches/affects tracker state.
        """
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()

        rows = []
        for box, conf, cls in zip(xyxy, confs, classes):
            cls_id = int(cls)
            x1, y1, x2, y2 = map(int, box)
            rows.append({
                "frame": frame_count,
                "class_id": cls_id,
                "class_name": self.class_names.get(cls_id, str(cls_id)),
                "confidence": round(float(conf), 4),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "is_tracked_class": cls_id in self.tracked_class_ids,
            })

        self._writer.writerows(rows)
        self._file.flush()

    def close(self):
        if self._file and not self._file.closed:
            self._file.close()
            print(f"[debug-detections] Finished. Full log at {self.csv_path}")
