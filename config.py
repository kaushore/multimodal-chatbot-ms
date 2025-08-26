import os
from dotenv import load_dotenv

load_dotenv()

# Azure OpenAI
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_ENDPOINT_URL = os.getenv("AZURE_ENDPOINT_URL", "")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION", "2024-10-21")
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_DEPLOYMENT_NAME", "")

# OpenAI public
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

# Chat / analysis behavior
RETURN_MODE = os.getenv("RETURN_MODE", "json").lower()
CAPTION_MAX_TOKENS = int(os.getenv("CAPTION_MAX_TOKENS", "50"))
ANALYSIS_MAX_TOKENS = int(os.getenv("ANALYSIS_MAX_TOKENS", "1000"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
CAPTION_TEMPERATURE = float(os.getenv("CAPTION_TEMPERATURE", "0.1"))

# Video analysis defaults
DEFAULT_OUTPUT_DIR = os.getenv("DEFAULT_OUTPUT_DIR", r"event_analysis")
DEFAULT_OUTPUT_DIR_OPEN_SOURCE = os.getenv("DEFAULT_OUTPUT_DIR_OPEN_SOURCE", r"event_analysis_open_source")
DEFAULT_SAMPLING_SECONDS = float(os.getenv("DEFAULT_SAMPLING_SECONDS", "1.0"))

# Chatbot retrieval / memory
MAX_FRAMES_CONTEXT = int(os.getenv("MAX_FRAMES_CONTEXT", "10"))
TIME_WINDOW_SEC = float(os.getenv("TIME_WINDOW_SEC", "1.0"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "400"))
