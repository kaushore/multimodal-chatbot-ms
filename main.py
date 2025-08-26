from __future__ import annotations
import json
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_OUTPUT_DIR_OPEN_SOURCE,
    DEFAULT_SAMPLING_SECONDS,
    RETURN_MODE,
)
from llm_api import LLMClient
from chatbot import VideoChatbot
from video_analyzer import VideoAnalyzer
from process_llm_response import LLMProcessor
from video_analyser_open_source import analyze_video_to_json


# ---------- FastAPI ----------
app = FastAPI(
    title="Video Analysis Chat Assistant",
    description="Analyse videos (OpenAI or Open-source) and chat over the generated JSONs.",
)

# ---------- State ----------
_llm: Optional[LLMClient] = None
_chatbot: Optional[VideoChatbot] = None


# ---------- Models ----------
class ChatQuery(BaseModel):
    session_id: str = Field(..., description="Unique session ID for conversation history.")
    video_name: Optional[str] = Field(
        None, description="Name of the video file (stem used to look up corresponding JSON)."
    )
    query: str = Field(..., description="User's question.")
    engine: Optional[str] = Field(
        None,
        description="Which analysis engine to use. Hints: 'openai' or 'open_source'. "
                    "If omitted, engine is auto-detected by JSON location.",
    )


class AnalyseVideoRequest(BaseModel):
    video_path: str = Field(..., description="Path to the video file.")
    sampling_rate_seconds: Optional[float] = Field(
        None, description="Frame sampling interval in seconds (defaults from config if None)."
    )


class AnalyseVideoOpenSourceRequest(BaseModel):
    video_path: str = Field(..., description="Path to the video file.")
    time_window_sec: float = Field(
        0.5, description="Window size in seconds for caption aggregation (e.g., 0.5, 1.0, 2.0)."
    )
    samples_per_window: int = Field(
        2, description="How many frames to sample per window (higher = more accurate, slower)."
    )


# ---------- Startup ----------
@app.on_event("startup")
def _startup():
    global _llm, _chatbot
    _llm = LLMClient.from_env()
    if _llm is None:
        print("No API key present. Configure Azure or OpenAI credentials.")
    else:
        _chatbot = VideoChatbot(_llm, openai_dir=DEFAULT_OUTPUT_DIR, open_source_dir=DEFAULT_OUTPUT_DIR_OPEN_SOURCE)
        print("Chatbot initialized with both OpenAI and Open-source analysis dirs.")


# ---------- Helpers ----------
def _require_chatbot() -> VideoChatbot:
    if _chatbot is None:
        raise HTTPException(status_code=500, detail="Chatbot not initialized (missing API credentials?).")
    return _chatbot


# ---------- APIs ----------
@app.post("/chat", summary="""Ask questions on video, Engine : 'openai' or 'open_source'""")
async def chat_endpoint(chat_query: ChatQuery):
    bot = _require_chatbot()
    try:
        reply = bot.respond(
            session_id=chat_query.session_id,
            video_name=chat_query.video_name,
            user_query=chat_query.query,
            engine=chat_query.engine,
        )
        return {
            "session_id": chat_query.session_id,
            "engine": chat_query.engine or "auto-detect",
            "response": reply,
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failure: {e}")


@app.get("/history/{session_id}", summary="Get conversation history")
async def get_history(session_id: str):
    bot = _require_chatbot()
    return {"session_id": session_id, "history": bot.history(session_id)}


@app.delete("/history/{session_id}", summary="Clear conversation history")
async def clear_history(session_id: str):
    bot = _require_chatbot()
    bot.clear_history(session_id)
    return {"session_id": session_id, "cleared": True}


@app.get("/", summary="Health check")
async def root():
    ok = _chatbot is not None
    return {
        "message": "OK" if ok else "Not ready",
        "openai_dir": str(Path(DEFAULT_OUTPUT_DIR).resolve()),
        "open_source_dir": str(Path(DEFAULT_OUTPUT_DIR_OPEN_SOURCE).resolve()),
    }


@app.post("/analyse-video", summary="Run analysis with OpenAI LLM and save JSON to the default output folder")
async def analyse_video(body: AnalyseVideoRequest):
    if _llm is None:
        raise HTTPException(status_code=500, detail="Missing API credentials.")
    try:
        processor = LLMProcessor(_llm)
        va = VideoAnalyzer(video_path=body.video_path, output_dir=DEFAULT_OUTPUT_DIR, processor=processor)
        rate = body.sampling_rate_seconds if body.sampling_rate_seconds is not None else DEFAULT_SAMPLING_SECONDS
        va.analyze(sampling_interval_secs=rate, return_mode=RETURN_MODE, extra_guidelines=None)
        out_path = str(Path(DEFAULT_OUTPUT_DIR) / (Path(body.video_path).stem + ".json"))
        return {"status": "success", "engine": "openai", "output_json": out_path}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")


@app.post("/analyse-video-open-source", summary="Run open-source BLIP+YOLO analysis and save JSON to the open-source folder")
async def analyse_video_open_source(body: AnalyseVideoOpenSourceRequest):
    try:
        out_path = analyze_video_to_json(
            video_path=body.video_path,
            out_dir=DEFAULT_OUTPUT_DIR_OPEN_SOURCE,
            time_window_sec=body.time_window_sec,
            samples_per_window=body.samples_per_window,
        )
        return {"status": "success", "engine": "open_source", "output_json": str(out_path)}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Open-source analysis failed: {e}")


# ---------- Entrypoint ----------
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
