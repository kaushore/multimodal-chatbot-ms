

# Multimodal Chat Assistant with Dual Analysis Pipelines

## 1. Project Overview

This project implements a sophisticated, multi-turn chat assistant capable of deep visual understanding from video inputs. The system features a unique **dual-pipeline architecture**, allowing video analysis to be performed by either a powerful **proprietary LLM (OpenAI/Azure)** or a fully **open-source stack (BLIP + YOLOv8)**.

Regardless of the engine chosen, the system processes a video, performs an analysis to identify and summarize events, and saves a structured JSON report. This report then serves as the knowledge base for a conversational API, where users can ask detailed, context-aware questions about the video content. The chatbot intelligently retrieves relevant context from the analysis to provide factual, multi-turn responses.

This dual-engine approach not only fulfills the core requirements but also provides a robust platform for benchmarking, cost management, and offline deployment.

## 2. System Architecture

The system is designed around a central FastAPI backend that orchestrates two distinct analysis pipelines and a unified chat interface.

```
+---------------------------+
|      User / Client        |
+-------------+-------------+
              |
              ▼
+---------------------------+
| FastAPI Backend (main.py) |
|   /analyse-video          |  &lt;-- OpenAI Pipeline
|   /analyse-video-open-source |  &lt;-- Open-Source Pipeline
|   /chat                   |  &lt;-- Unified Chat Interface
+-------------+-------------+
              |
+-------------+------------------------------------------------+
|                                                              |
▼                                                              ▼
+-----------------------------+      +-----------------------------------------+
|    OpenAI Analysis Pipeline     |      |       Open-Source Analysis Pipeline       |
|    (video_analyzer.py)        |      |  (video_analyser_open_source.py)      |
|                             |      |                                         |
| 1. [VideoAnalyzer]          |      | 1. [VideoAnalyzer] Samples frames in    |
|    Samples frames.          |      |    time windows (e.g., every 0.5s).   |
|                             |      |                                         |
| 2. [LLMProcessor]           |      | 2. For each frame, gets a base caption  |
|    - Stage 1: Captions frames.|      |    from a **BLIP** model.               |
|    - Stage 2: Analyzes full   |      |                                         |
|      timeline for events.     |      | 3. Also detects objects with counts     |
|                             |      |    using a **YOLOv8** model.            |
| 3. [LLMClient]              |      |                                         |
|    Communicates with API.   |      | 4. **Boosts** the BLIP caption by         |
|                             |      |    appending detected YOLO object names.|
|                             |      |                                         |
| 4. Saves detailed JSON report.|      | 5. Saves a windowed JSON report.        |
+-------------+---------------+      +----------------------+------------------+
              |                                              |
              +-----------------------+----------------------+
                                      |
                                      ▼
                      +-----------------------------+
                      |  Analysis JSON Datastores   |
                      | - event_analysis/           | (OpenAI)
                      | - event_analysis_open_source/ | (Open-Source)
                      +-----------------------------+
                                      |
                                      ▼
+--------------------------------------------------------------------+
|                  Unified Conversational Chat                         |
|                       (chatbot.py)                                 |
|                                                                    |
| 1. [VideoChatbot] Loads analysis from the correct directory        |
|    (auto-detects engine or uses user hint).                        |
|                                                                    |
| 2. [Context Builder] Retrieves query-relevant summary, events,     |
|    and frame captions from the loaded JSON.                        |
|                                                                    |
| 3. [LLMClient] Sends compact context + history + query to LLM.     |
|                                                                    |
| 4. [History Manager] Saves Q&A log to chat_history/*.json.         |
+--------------------------------------------------------------------+
```


### Open-Source Caption Generation (BLIP + YOLO)

The open-source pipeline (`video_analyser_open_source.py`) uses a clever, two-model approach to generate high-fidelity captions without relying on a large language model:

1. **Base Captioning with BLIP:** For a given frame, the **Salesforce/blip-image-captioning-base** model is used to generate a general, descriptive sentence (e.g., "a motorcycle on a city street").
2. **Object Detection with YOLO:** Simultaneously, a **YOLOv8n** model processes the same frame to detect and count specific, relevant objects from the COCO dataset (e.g., `{"motorcycle": 1, "car": 2, "traffic light": 1}`).
3. **Caption Boosting:** The system intelligently combines these two outputs. It checks which objects detected by YOLO were *not* mentioned in the generic BLIP caption and appends them to create a "boosted" caption. For example:
    - **BLIP Caption:** "a motorcycle on a city street"
    - **YOLO Detections:** `car`, `traffic light`
    - **Final Boosted Caption:** "a motorcycle on a city street. Visible: car, traffic light."

This technique significantly enhances the specificity and factual accuracy of the open-source analysis, making it a viable alternative to the proprietary LLM approach.

## 3. Tech Stack Justification

- **Backend:** **Python** with **FastAPI** for its high performance, async capabilities, and excellent AI/ML ecosystem support.
- **Proprietary VLM API:** **OpenAI / Azure OpenAI** for state-of-the-art vision and reasoning, used as the high-performance baseline. The `LLMClient` provides a flexible, provider-agnostic interface.
- **Open-Source VLM Stack:**
    - **BLIP (`Salesforce/blip-image-captioning-base`):** Chosen for its strong performance as a dedicated image captioning model that is relatively lightweight.
    - **YOLOv8n (`ultralytics`):** Selected for its exceptional speed and accuracy in real-time object detection, serving as the "eyes" for specific nouns in the scene.


## 4. Setup and Installation

**Prerequisites:**

- Python 3.9+
- PyTorch with CUDA support (recommended for open-source models).
- An LLM API key (for the OpenAI pipeline).

**1. Clone the Repository \& Install Dependencies:**

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install -r requirements.txt
```

*(Note: Create a `requirements.txt` file containing `fastapi`, `uvicorn[standard]`, `openai`, `python-dotenv`, `opencv-python`, `numpy`, `torch`, `transformers`, and `ultralytics`)*.

**2. Configure Environment Variables:**
Create a `.env` file in the root directory. Provide credentials for either Azure or OpenAI to enable the closed-source pipeline.

```env
# For Azure OpenAI
AZURE_OPENAI_API_KEY="YOUR_AZURE_API_KEY"
AZURE_ENDPOINT_URL="YOUR_AZURE_ENDPOINT_URL"
AZURE_API_VERSION="YOUR_API_VERSION"
AZURE_DEPLOYMENT_NAME="YOUR_AZURE_DEPLOYMENT_ID"

# Or, for public OpenAI
OPENAI_API_KEY="sk-YOUR_OPENAI_API_KEY"
OPENAI_MODEL="gpt-4o"
```

**3. Run the Server:**

```bash
python main.py
```

The API is available at `http://127.0.0.1:8000`. Interactive docs are at `http://127.0.0.1:8000/docs`.

## 5. Usage Instructions

### A) Closed-source (OpenAI/Azure) Flow

**1. Analyse a Video:**

- **Endpoint:** `POST /analyse-video`
- **Body:**

```json
{ "video_path": "eval_dataset/test_sample4.mp4", "sampling_rate_seconds": 0.5 }
```

- This saves a detailed report to `event_analysis/test_sample4.json`.


### B) Open-source (BLIP + YOLO) Flow

**1. Analyse a Video:**

- **Endpoint:** `POST /analyse-video-open-source`
- **Body:**

```json
{ "video_path": "eval_dataset/test_sample1.webm", "time_window_sec": 0.5, "samples_per_window": 2 }
```

- This saves a windowed report to `event_analysis_open_source/test_sample1.json`.


### C) Chatting about Any Analyzed Video

- **Endpoint:** `POST /chat`
- **Body (Auto-detect engine):**

```json
{ "session_id": "user123", "video_name": "test_sample4.mp4", "query": "Were there any anomalies?" }
```

- **Body (Specify open-source engine):**

```json
{ "session_id": "user123", "video_name": "test_sample1.webm", "query": "What objects were visible at 00:00:02?", "engine": "open_source" }
```


### D) Conversation History

- **Get history:** `GET /history/{session_id}`
- **Clear history:** `DELETE /history/{session_id}`

