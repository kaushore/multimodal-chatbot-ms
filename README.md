

# Multimodal Chat Assistant for Visual Understanding

## 1. Project Overview

This project implements a sophisticated, multi-turn chat assistant capable of visual understanding from video inputs. The system processes a video, performs a two-stage AI analysis to identify and summarize notable events (including anomalies or guideline violations), and then exposes this analysis through a conversational API. Users can ask detailed, context-aware questions about the video content, and the assistant will provide factual answers based exclusively on the generated analysis.

The architecture is designed to be modular and performant, using configurable frame sampling to efficiently handle videos of varying lengths and frame rates. The core of the system is built on a powerful Vision-Language Model (VLM) accessed via a provider-agnostic API client, making it adaptable to both commercial (Azure, OpenAI) and future open-source models.

## 2. System Architecture

The system is composed of two primary workflows: **Video Analysis** and **Conversational Chat**, orchestrated by a FastAPI backend.

```
+-----------------------------+
|        User / Client        |
+--------------+--------------+
               |
               ▼
+-----------------------------+
|    FastAPI Backend (main.py)    |
|  [ /analyse-video | /chat ]  |
+--------------+--------------+
               |
+--------------------------------v---------------------------------+
|               Video Analysis Workflow                              |
|                                                                    |
|  [VideoAnalyzer] -> Samples frames from video file                 |
|        |                                                           |
|        v                                                           |
|  [LLMProcessor] -> STAGE 1: Captions each frame (via LLMClient)    |
|        |                                                           |
|        v                                                           |
|  [LLMProcessor] -> STAGE 2: Analyzes full timeline for events      |
|        |                                                           |
|        v                                                           |
|  [JSON Report] -> Saves detailed analysis to event_analysis/*.json |
+--------------------------------------------------------------------+

+--------------------------------v----------------------------------+
|               Conversational Chat Workflow                         |
|                                                                    |
|  [VideoChatbot] -> Loads analysis from event_analysis/*.json      |
|        |                                                           |
|        v                                                           |
|  [Context Builder] -> Retrieves relevant summary, events & frames  |
|        |             based on query (time/keyword)                 |
|        v                                                           |
|  [LLMClient] -> Sends compact context + history + query to LLM     |
|        |                                                           |
|        v                                                           |
|  [History Manager] -> Saves Q&A to chat_history/*.json (per session)|
+--------------------------------------------------------------------+
```

- **FastAPI Backend (`main.py`):** The central server that exposes endpoints for analyzing videos and chatting.
- **Video Analyzer (`video_analyzer.py`):** Handles video loading and frame sampling. It orchestrates the analysis process by passing frame data to the `LLMProcessor`.
- **LLM Processor (`process_llm_response.py`):** Contains the core AI logic. It captions individual frames and then performs a higher-level analysis on the complete timeline of captions to generate the final JSON report.
- **LLM Client (`llm_api.py`):** A provider-agnostic client that can connect to either Azure OpenAI or public OpenAI APIs based on environment variables. This makes the system flexible and easy to reconfigure.
- **Video Chatbot (`chatbot.py`):** Manages the conversational logic. It loads the pre-generated analysis, builds a focused context for each user query, manages conversation history, and generates responses.
- **JSON Datastores:** The system uses the file system for persistence:
    - `event_analysis/`: Stores the detailed analysis report for each video.
    - `chat_history/`: Stores the conversation log for each user session, enabling multi-turn memory.


## 3. Tech Stack Justification

- **Backend:** **Python** with **FastAPI**.
    - **Python** was chosen for its unparalleled ecosystem of AI/ML libraries, including `opencv-python` for video processing and direct integration with LLM providers.
    - **FastAPI** provides a modern, high-performance, asynchronous framework that is ideal for I/O-bound AI workloads. Its automatic generation of interactive API documentation (`/docs`) significantly speeds up development and testing.
- **VLM API:** **OpenAI / Azure OpenAI**.
    - The system is built using the OpenAI API for its state-of-the-art vision and language models (like GPT-4o), which are highly effective for both the granular task of frame captioning and the nuanced reasoning required for high-level event analysis.
    - The custom `LLMClient` class was implemented to be **provider-agnostic**. It automatically detects credentials for Azure first, then falls back to OpenAI, making the system flexible and ready for future extension to other providers or open-source models without altering the core business logic.


## 4. Setup and Installation

**Prerequisites:**

- Python 3.9+
- An LLM API key from either Azure OpenAI or OpenAI.

**1. Clone the Repository:**

```bash
git clone <your-repo-url>
cd <your-repo-name>
```

**2. Install Dependencies:**

```bash
pip install -r requirements.txt
```

*(Note: You will need to create a `requirements.txt` file containing `fastapi`, `uvicorn[standard]`, `openai`, `python-dotenv`, `opencv-python`, and `numpy`)*.

**3. Configure Environment Variables:**
Create a file named `.env` in the root directory of the project and populate it with your API credentials. The system will automatically detect which provider to use based on the variables present.

*For Azure OpenAI:*

```env
AZURE_OPENAI_API_KEY="YOUR_AZURE_API_KEY"
AZURE_ENDPOINT_URL="YOUR_AZURE_ENDPOINT_URL"
AZURE_API_VERSION="YOUR_API_VERSION"
AZURE_DEPLOYMENT_NAME="YOUR_AZURE_DEPLOYMENT_ID"
```

*Or, for public OpenAI:*

```env
OPENAI_API_KEY="sk-YOUR_OPENAI_API_KEY"
OPENAI_MODEL="gpt-4o"
```

**4. Run the Server:**

```bash
python main.py
```

The application will be available at `http://127.0.0.1:8000`. You can access the interactive API documentation at `http://127.0.0.1:8000/docs`.

## 5. Usage Instructions

All interactions are done via the API endpoints. You can use the interactive `/docs` page or a tool like `curl` or Postman.

**1. Analyse a Video:**
First, you must analyze a video to generate its corresponding JSON knowledge base.

- **Endpoint:** `POST /analyse-video`
- **Example Request Body:**

```json
{
  "video_path": "eval_dataset/test_sample4.mp4",
  "sampling_rate_seconds": 0.5
}
```

- This will process the video and save its analysis to `event_analysis/test_sample4.json`.

**2. Ask Questions about the Video:**
Once a video is analyzed, you can start a conversation.

- **Endpoint:** `POST /chat`
- **Example Request Body (First Question):**

```json
{
  "session_id": "user_session_abc",
  "video_name": "test_sample4.mp4",
  "query": "Were there any anomalies in this video?"
}
```

- **Example Request Body (Follow-up Question):**

```json
{
  "session_id": "user_session_abc",
  "video_name": "test_sample4.mp4",
  "query": "Tell me more about what happened at 00:00:15."
}
```


**3. View or Clear Conversation History:**

- **View History:** `GET /history/{session_id}`
- **Clear History:** `DELETE /history/{session_id}`

