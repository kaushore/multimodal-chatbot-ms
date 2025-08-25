import cv2
import json
import base64
from pathlib import Path
from typing import Dict, List

from config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAMPLING_SECONDS,
    RETURN_MODE,
)
from llm_api import LLMClient
from process_llm_response import LLMProcessor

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

class VideoAnalyzer:
    def __init__(self, video_path: str, output_dir: str, processor: LLMProcessor):
        self.video_path = Path(video_path)
        self.output_dir = Path(output_dir)
        self.processor = processor
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save_report(self, report: dict):
        out = self.output_dir / f"{self.video_path.stem}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)
        print(f"\nFinal analysis report saved to: {out}")

    def analyze(self, sampling_interval_secs: float, return_mode: str = RETURN_MODE, extra_guidelines: str | None = None):
        cap = cv2.VideoCapture(str(self.video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_secs = total_frames / fps

        print(f"Video Loaded: {self.video_path.name} | Duration: {_to_centiseconds_hhmmss(duration_secs)} | FPS: {int(fps)}")
        print(f"Processing 1 frame every {sampling_interval_secs} second(s)...")
        print("--- STAGE 1: Generating frame-by-frame captions ---")

        frame_by_frame_log: List[Dict[str, str]] = []
        sec = 0.0
        while sec < duration_secs + 1e-6:
            cap.set(cv2.CAP_PROP_POS_MSEC, int(sec * 1000))
            ret, frame = cap.read()
            if not ret:
                break

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                break
            img_b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")

            ts = _to_centiseconds_hhmmss(sec)
            print(f"  > Processing {ts}...")
            caption = self.processor.caption_frame_b64(img_b64)
            if caption:
                frame_by_frame_log.append({"timestamp": ts, "caption": caption})

            sec += sampling_interval_secs

        cap.release()
        print("--- STAGE 1 Complete ---")

        if not frame_by_frame_log:
            print("Could not generate any captions. Aborting.")
            return

        print("\n--- STAGE 2: High-level analysis ---")
        try:
            final_analysis = self.processor.analyze_timeline(
                frame_by_frame_log, return_mode=return_mode, extra_guidelines=extra_guidelines
            )
            print("--- STAGE 2 Complete ---")
        except Exception as e:
            print(f"Fatal Error: Analysis failed. Final error: {e}")
            final_analysis = {"notable_events": [], "narrative_summary": "Analysis failed."}

        final_report = {
            "source_video": self.video_path.name,
            "frame_by_frame_log": frame_by_frame_log,
            "high_level_analysis": final_analysis,
        }

        self._save_report(final_report)
        print("\n--- Final Narrative Summary ---")
        print(final_analysis.get("narrative_summary", "No summary generated."))
        print("-----------------------------\n")

if __name__ == "__main__":
    VIDEO_FILE_PATH = "eval_dataset\test_sample3.mp4"
    OUTPUT_FOLDER = DEFAULT_OUTPUT_DIR
    SAMPLING_RATE_SECONDS = 0.5

    llm = LLMClient.from_env()
    if llm is None:
        print("No API key present. Configure Azure or OpenAI credentials.")
    else:
        processor = LLMProcessor(llm)
        try:
            analyzer = VideoAnalyzer(video_path=VIDEO_FILE_PATH, output_dir=OUTPUT_FOLDER, processor=processor)
            analyzer.analyze(sampling_interval_secs=SAMPLING_RATE_SECONDS, return_mode=RETURN_MODE, extra_guidelines=None)
        except FileNotFoundError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
