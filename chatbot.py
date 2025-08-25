from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional

from llm_api import LLMClient
from config import (
    DEFAULT_OUTPUT_DIR,
    MAX_FRAMES_CONTEXT,
    TIME_WINDOW_SEC,
    TEMPERATURE,
    MAX_TOKENS,
)

TIME_REGEX = re.compile(r"\b(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?\b")


def _hhmmss_to_seconds(ts: str) -> Optional[float]:
    m = TIME_REGEX.search(ts)
    if not m:
        return None
    hh, mm, ss, frac = m.groups()
    total = int(hh) * 3600 + int(mm) * 60 + int(ss)
    if frac:
        if len(frac) == 1:
            total += int(frac) / 10.0
        elif len(frac) == 2:
            total += int(frac) / 100.0
        else:
            total += int(frac) / 1000.0
    return total


class VideoChatbot:
    def __init__(self, llm: LLMClient, analyses_dir: str = DEFAULT_OUTPUT_DIR, history_dir: str = "chat_history"):
        self.llm = llm
        self.analyses_dir = Path(analyses_dir)
        self.history_dir = Path(history_dir)
        self.history_dir.mkdir(parents=True, exist_ok=True)

    def _analysis_path(self, video_name: str) -> Path:
        return self.analyses_dir / f"{Path(video_name).stem}.json"

    def _load_analysis(self, video_name: str) -> Dict[str, Any]:
        p = self._analysis_path(video_name)
        if not p.exists():
            raise FileNotFoundError(f"Analysis JSON not found for video '{video_name}' at {p}")
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def _history_file(self, session_id: str) -> Path:
        return self.history_dir / f"{session_id}.json"

    def _load_history(self, session_id: str) -> List[Dict[str, str]]:
        p = self._history_file(session_id)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save_history(self, session_id: str, history: List[Dict[str, str]]):
        with open(self._history_file(session_id), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _keyword_score(caption: str, words: List[str]) -> int:
        import re as _re
        cset = set(_re.findall(r"[a-z0-9]+", caption.lower()))
        wset = set(_re.findall(r"[a-z0-9]+", " ".join(words).lower()))
        return len(cset.intersection(wset))

    def _frames_near_time(self, target_sec: float, frames: List[Dict[str, str]], window: float) -> List[Dict[str, str]]:
        out = []
        for item in frames:
            ts = item.get("timestamp", "")
            s = _hhmmss_to_seconds(ts)
            if s is None:
                continue
            if abs(s - target_sec) <= window:
                out.append(item)
        out.sort(key=lambda x: abs(_hhmmss_to_seconds(x["timestamp"]) - target_sec))  # type: ignore
        return out

    def _keyword_frames(self, query: str, frames: List[Dict[str, str]], k: int) -> List[Dict[str, str]]:
        words = query.split()
        rows = [(item, self._keyword_score(item.get("caption", ""), words)) for item in frames]
        rows.sort(key=lambda x: x[1], reverse=True)
        best = [r[0] for r in rows if r[1] > 0][:k]
        if not best and frames:
            step = max(1, len(frames) // max(k, 1))
            best = frames[::step][:k]
        return best

    def _build_retrieved_context(self, user_query: str, data: Dict[str, Any]) -> Dict[str, Any]:
        frames = data.get("frame_by_frame_log", []) or []
        high = data.get("high_level_analysis", {}) or {}
        notable = high.get("notable_events", []) or []
        summary = high.get("narrative_summary", "")
        source_video = data.get("source_video", "")

        time_match = TIME_REGEX.search(user_query)
        selected_frames: List[Dict[str, str]] = []
        if time_match:
            tsec = _hhmmss_to_seconds(time_match.group(0))
            if tsec is not None:
                selected_frames = self._frames_near_time(tsec, frames, TIME_WINDOW_SEC)
        if not selected_frames:
            selected_frames = self._keyword_frames(user_query, frames, MAX_FRAMES_CONTEXT)

        mentions_violations = bool(re.search(r"\b(violation|adherent|adherence|notable|event|incident|safety)\b", user_query, re.I))
        selected_notable = notable if (mentions_violations or notable) else []
        selected_frames = selected_frames[:MAX_FRAMES_CONTEXT]

        return {
            "source_video": source_video,
            "narrative_summary": summary,
            "notable_events": selected_notable,
            "frames": selected_frames,
        }

    @staticmethod
    def _make_system_prompt(compact_context: Dict[str, Any]) -> str:
        ctx_json = json.dumps(compact_context, ensure_ascii=False, indent=2)
        return (
            "You are a helpful analyst answering questions about a single video.\n"
            "Only use the data provided below (do NOT invent facts). If the answer is not present, say so briefly.\n"
            "Cite times exactly as HH:MM:SS.ff as shown.\n\n"
            "=== CONTEXT (subset of the analysis JSON) ===\n"
            f"{ctx_json}\n"
            "=== END CONTEXT ==="
        )

    def respond(self, session_id: str, video_name: Optional[str], user_query: str) -> str:
        if not video_name:
            return "Please tell me which video you're asking about (provide the video file name)."

        data = self._load_analysis(video_name)
        compact_context = self._build_retrieved_context(user_query, data)
        system_prompt = self._make_system_prompt(compact_context)

        history = self._load_history(session_id)
        prior_text = "\n".join(
            [f"Q: {h['Query']}\nA: {h['Answer']}" for h in history]
        )
        user_block = f"{prior_text}\n\nCURRENT QUESTION:\n{user_query}" if prior_text else f"CURRENT QUESTION:\n{user_query}"

        raw = self.llm.chat(
            system_content=system_prompt,
            user_content=user_block,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )
        bot_response = (raw or "").strip()

        history.append({
            "Query": user_query,
            "Filename": f"{Path(video_name).stem}.json",
            "Answer": bot_response
        })
        self._save_history(session_id, history)
        return bot_response

    def history(self, session_id: str) -> List[Dict[str, str]]:
        return self._load_history(session_id)

    def clear_history(self, session_id: str) -> None:
        f = self._history_file(session_id)
        if f.exists():
            f.unlink()
