"""
Single-JSON Video Caption Extractor (BLIP + YOLO nouns, windowed)
- Writes ONE file named <video_stem>.json.
- Improves caption fidelity by appending nouns detected via YOLOv8n.
- Picks the best frame per window from 2 samples (more detections).

"""
from __future__ import annotations
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple

import math
import cv2
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor
from ultralytics import YOLO


# ---------------- helpers ----------------

def _to_centiseconds_hhmmss(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    total_cs = int(round(seconds * 100))
    secs_total = total_cs // 100
    cs = total_cs % 100
    hh = secs_total // 3600
    mm = (secs_total % 3600) // 60
    ss = secs_total % 60
    return f"{hh:02}:{mm:02}:{ss:02}.{cs:02}"


@dataclass
class WindowRecord:
    t_start: float
    t_end: float
    ts_start: str
    ts_end: str
    caption: str
    caption_boosted: str
    objects: Dict[str, int]


# ---------------- BLIP captioner ----------------

class BlipCaptioner:
    def __init__(self, model_id: str = "Salesforce/blip-image-captioning-base"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def caption_image(self, image_bgr) -> str:
        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=25)
        return self.processor.tokenizer.decode(out[0], skip_special_tokens=True)


# ---------------- YOLO noun helper ----------------

COCO_KEEP = {"person","bicycle","car","motorcycle","bus","truck","traffic light","stop sign"}

class YoloNouns:
    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.20, imgsz: int = 960, min_area: int = 20*20):
        self.model = YOLO(model_name)
        self.conf = conf
        self.imgsz = imgsz
        self.min_area = min_area
        self.device = 0 if torch.cuda.is_available() else "cpu"

    @torch.no_grad()
    def detect_counts(self, frame_bgr) -> Tuple[Dict[str,int], List[Dict[str,Any]]]:
        if frame_bgr is None:
            return {}, []
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.model.predict(source=frame_rgb, verbose=False, conf=self.conf, imgsz=self.imgsz, device=self.device)
        if not res:
            return {}, []
        r = res[0]
        names = getattr(r, "names", {})
        boxes = r.boxes
        counts: Dict[str, int] = {}
        detailed: List[Dict[str, Any]] = []
        for b in boxes:
            cls_id = int(b.cls.item())
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            if label not in COCO_KEEP:
                continue
            conf = float(b.conf.item()) if hasattr(b, "conf") else 0.0
            if label == "traffic light" and conf < 0.40:
                continue
            x1,y1,x2,y2 = b.xyxy[0].tolist()
            if (x2-x1)*(y2-y1) < self.min_area:
                continue
            counts[label] = counts.get(label, 0) + 1
            detailed.append({"label": label, "conf": conf, "bbox": [round(v,2) for v in [x1,y1,x2,y2]]})
        return counts, detailed


# ---------------- core ----------------

def analyze_video_to_json(video_path: str, out_dir: str, time_window_sec: float, samples_per_window: int = 2) -> Path:
    vp = Path(video_path); od = Path(out_dir)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")
    od.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {vp}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0.0

    captioner = BlipCaptioner()
    nouns = YoloNouns()

    windows: List[WindowRecord] = []
    t_start = 0.0

    while t_start < max(duration, 1e-6):
        t_end = min(t_start + time_window_sec, duration)

        # sample a few candidate timestamps within the window and pick the most informative
        times = []
        if samples_per_window <= 1:
            times = [(t_start + t_end) / 2.0]
        else:
            step = (t_end - t_start) / (samples_per_window + 1)
            times = [t_start + (i+1)*step for i in range(samples_per_window)]

        best = None  # (score, caption, counts)
        for t_mid in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, int(t_mid * 1000))
            ok, frame = cap.read()
            if not ok:
                continue
            counts, _ = nouns.detect_counts(frame)
            caption = captioner.caption_image(frame)
            score = sum(counts.values())
            if best is None or score > best[0]:
                best = (score, caption, counts)

        if best is None:
            break

        _, caption, counts = best
        # noun boost: append labels not already present in caption text
        cap_low = caption.lower()
        add = [lbl for lbl in sorted(counts.keys()) if lbl not in cap_low]
        caption_boosted = f"{caption}. Visible: {', '.join(add)}." if add else caption

        windows.append(WindowRecord(
            t_start=round(t_start, 3),
            t_end=round(t_end, 3),
            ts_start=_to_centiseconds_hhmmss(t_start),
            ts_end=_to_centiseconds_hhmmss(t_end),
            caption=caption,
            caption_boosted=caption_boosted,
            objects=counts
        ))

        t_start = t_end

    cap.release()

    report: Dict[str, Any] = {
        "video_path": vp.as_posix(),
        "fps": fps,
        "duration": duration,
        "time_window_sec": float(time_window_sec),
        "windows": [asdict(w) for w in windows],
    }

    out_path = od / f"{vp.stem}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    # Hardcode paths + user-controlled window size
    VIDEO_PATH = r"eval_dataset/test_sample1.webm"
    OUTPUT_DIR = "event_analysis_open_source"
    TIME_WINDOW_SEC = 0.5      # e.g., 0.5, 1.0, 2.0
    SAMPLES_PER_WINDOW = 2     # try 2–3 , higher on high compute devices

    analyze_video_to_json(VIDEO_PATH, OUTPUT_DIR, TIME_WINDOW_SEC, SAMPLES_PER_WINDOW)
