from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAMPLING_SECONDS,
    RETURN_MODE,
)
from llm_api import LLMClient
from chatbot import VideoChatbot
from video_analyzer import VideoAnalyzer
from process_llm_response import LLMProcessor


# ---------- FastAPI ----------
app = FastAPI(
    title="Video Analysis Chat Assistant",
    description="Analyse videos and chat over the generated JSON.",
)

# ---------- State ----------
_llm: Optional[LLMClient] = None
_chatbot: Optional[VideoChatbot] = None


# ---------- Models ----------
class ChatQuery(BaseModel):
    session_id: str
    video_name: Optional[str] = None  # the JSON is looked up by this name; if absent, bot asks for it
    query: str

class AnalyseVideoRequest(BaseModel):
    video_path: str
    sampling_rate_seconds: Optional[float] = None  # default from config if None


# ---------- Startup ----------
@app.on_event("startup")
def _startup():
    global _llm, _chatbot
    _llm = LLMClient.from_env()
    if _llm is None:
        print("No API key present. Configure Azure or OpenAI credentials.")
    else:
        _chatbot = VideoChatbot(_llm, analyses_dir=DEFAULT_OUTPUT_DIR)
        print("Chatbot initialized.")


# ---------- Helpers ----------
def _require_chatbot() -> VideoChatbot:
    if _chatbot is None:
        raise HTTPException(status_code=500, detail="Chatbot not initialized (missing API credentials?).")
    return _chatbot


# ---------- APIs ----------
@app.post("/chat", summary="Ask a question about a specific video JSON")
async def chat_endpoint(chat_query: ChatQuery):
    bot = _require_chatbot()
    try:
        reply = bot.respond(chat_query.session_id, chat_query.video_name, chat_query.query)
        return {"session_id": chat_query.session_id, "response": reply}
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
    loaded_dir = str(Path(DEFAULT_OUTPUT_DIR).resolve())
    return {"message": "OK" if ok else "Not ready", "analyses_dir": loaded_dir}

@app.post("/analyse-video", summary="Run analysis over a video and save JSON to the default output folder")
async def analyse_video(body: AnalyseVideoRequest):
    if _llm is None:
        raise HTTPException(status_code=500, detail="Missing API credentials.")
    try:
        processor = LLMProcessor(_llm)
        va = VideoAnalyzer(video_path=body.video_path, output_dir=DEFAULT_OUTPUT_DIR, processor=processor)
        rate = body.sampling_rate_seconds if body.sampling_rate_seconds is not None else DEFAULT_SAMPLING_SECONDS
        va.analyze(sampling_interval_secs=rate, return_mode=RETURN_MODE, extra_guidelines=None)
        out_path = str(Path(DEFAULT_OUTPUT_DIR) / (Path(body.video_path).stem + ".json"))
        return {"status": "success", "output_json": out_path}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")


# ---------- Entrypoint ----------
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
