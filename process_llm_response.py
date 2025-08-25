from __future__ import annotations
from typing import Optional, List, Dict, Any, Union
import json
import re

from llm_api import LLMClient
import prompts
from config import (
    CAPTION_MAX_TOKENS,
    ANALYSIS_MAX_TOKENS,
    TEMPERATURE,
    CAPTION_TEMPERATURE,
    RETURN_MODE,
)


class JSONTools:
    @staticmethod
    def extract_first_object(text: str) -> Optional[str]:
        if not text:
            return None
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        if fenced:
            return fenced.group(1).strip()
        start = text.find("{")
        if start == -1:
            return None
        stack = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                stack += 1
            elif text[i] == "}":
                stack -= 1
                if stack == 0:
                    return text[start : i + 1]
        return None

    @staticmethod
    def loads_maybe(raw: str) -> Optional[dict]:
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            extracted = JSONTools.extract_first_object(raw)
            if extracted:
                try:
                    return json.loads(extracted)
                except Exception:
                    return None
            return None


class TextToEventsParser:
    def parse(self, text: str) -> Dict[str, Any]:
        if not text:
            return {"notable_events": [], "narrative_summary": "No summary generated."}

        narrative = ""
        events: List[dict] = []

        nm = re.search(
            r"(?:^|\n)\s*NARRATIVE\s*:\s*(.+?)(?:\n\s*NOTABLE\s+EVENTS\s*:|\Z)",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        narrative = nm.group(1).strip() if nm else text.strip()

        em = re.search(r"\n\s*NOTABLE\s+EVENTS\s*:\s*(.+)\Z", text, re.DOTALL | re.IGNORECASE)
        if em:
            block = em.group(1)
            lines = [ln.strip("-* \t") for ln in block.strip().splitlines() if ln.strip()]
            for ln in lines:
                parts = [p.strip() for p in ln.split("|")]
                if len(parts) >= 3:
                    time_part, status, desc = parts[0], parts[1], parts[2]
                    reason = parts[3] if len(parts) > 3 else ""
                    tmatch = re.match(
                        r"(\d{2}:\d{2}:\d{2}\.\d{2})\s*-\s*(\d{2}:\d{2}:\d{2}\.\d{2})", time_part
                    )
                    if tmatch:
                        events.append(
                            {
                                "event_description": desc,
                                "start_time": tmatch.group(1),
                                "end_time": tmatch.group(2),
                                "status": status,
                                "reason": reason,
                            }
                        )

        return {"notable_events": events, "narrative_summary": narrative}


class FrameCaptioner:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def caption_b64(self, frame_b64: str) -> Optional[str]:
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}}]
        text = self.llm.chat(
            system_content=prompts.caption_system_prompt(),
            user_content=content,
            max_tokens=CAPTION_MAX_TOKENS,
            temperature=CAPTION_TEMPERATURE,
            response_format_json=False,
        )
        text = (text or "").strip().replace('"', "")
        return text or None


class TimelineAnalyzer:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self._text_parser = TextToEventsParser()

    def analyze(
        self,
        timeline: Union[str, List[Dict[str, str]]],
        *,
        return_mode: str = RETURN_MODE,
        extra_guidelines: Optional[str] = None,
    ) -> Dict[str, Any]:
        timeline_str = self._to_timeline_str(timeline)

        if return_mode == "json":
            try:
                raw = self.llm.chat(
                    system_content=prompts.analysis_json_system_prompt(),
                    user_content=prompts.analysis_json_user_prompt(timeline_str, extra_guidelines),
                    max_tokens=ANALYSIS_MAX_TOKENS,
                    temperature=TEMPERATURE,
                    response_format_json=True,
                )
                data = JSONTools.loads_maybe(raw)
                if not data or "narrative_summary" not in data or "notable_events" not in data:
                    raise ValueError("invalid json")
                return data
            except Exception:
                pass

        raw = self.llm.chat(
            system_content=prompts.analysis_text_system_prompt(),
            user_content=prompts.analysis_text_user_prompt(timeline_str, extra_guidelines),
            max_tokens=ANALYSIS_MAX_TOKENS,
            temperature=TEMPERATURE,
            response_format_json=False,
        )
        parsed = self._text_parser.parse(raw or "")
        parsed.setdefault("notable_events", [])
        parsed.setdefault("narrative_summary", raw if not parsed.get("narrative_summary") else parsed["narrative_summary"])
        return parsed

    @staticmethod
    def _to_timeline_str(t: Union[str, List[Dict[str, str]]]) -> str:
        if isinstance(t, str):
            return t
        return "\n".join(f"- {row.get('timestamp','')}: {row.get('caption','')}" for row in t or [])


class LLMProcessor:
    def __init__(self, llm: LLMClient):
        self.captioner = FrameCaptioner(llm)
        self.analyzer = TimelineAnalyzer(llm)

    def caption_frame_b64(self, frame_b64: str) -> Optional[str]:
        return self.captioner.caption_b64(frame_b64)

    def analyze_timeline(
        self,
        timeline: Union[str, List[Dict[str, str]]],
        *,
        return_mode: str = RETURN_MODE,
        extra_guidelines: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.analyzer.analyze(timeline, return_mode=return_mode, extra_guidelines=extra_guidelines)
