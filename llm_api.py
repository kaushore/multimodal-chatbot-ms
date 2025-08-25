from __future__ import annotations
from typing import Any, Dict, List, Optional, Union

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore

try:
    from openai import AzureOpenAI
except Exception:
    AzureOpenAI = None  # type: ignore

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_ENDPOINT_URL,
    AZURE_API_VERSION,
    AZURE_DEPLOYMENT_NAME,
)


class LLMClient:
    """Provider-agnostic chat client with a single chat() interface."""

    def __init__(self, *, provider: str, client: Any, model_or_deployment: str):
        self.provider = provider  # "openai" | "azure"
        self.client = client
        self.model_or_deployment = model_or_deployment

    @classmethod
    def from_env(cls) -> Optional["LLMClient"]:
        # Check Azure first
        if all([AZURE_OPENAI_API_KEY, AZURE_ENDPOINT_URL, AZURE_API_VERSION, AZURE_DEPLOYMENT_NAME]):
            if AzureOpenAI is None:
                raise RuntimeError("Azure OpenAI SDK not available.")
            client = AzureOpenAI(
                api_key=AZURE_OPENAI_API_KEY,
                azure_endpoint=AZURE_ENDPOINT_URL,
                api_version=AZURE_API_VERSION,
            )
            return cls(provider="azure", client=client, model_or_deployment=AZURE_DEPLOYMENT_NAME)

        # Otherwise check OpenAI
        import os
        openai_key = os.getenv("OPENAI_API_KEY", "")
        if openai_key:
            if OpenAI is None:
                raise RuntimeError("OpenAI SDK not available.")
            model = os.getenv("OPENAI_MODEL", "gpt-4o")
            client = OpenAI(api_key=openai_key)
            return cls(provider="openai", client=client, model_or_deployment=model)

        print("No API key present: provide Azure or OpenAI credentials.")
        return None

    def chat(
        self,
        system_content: Union[str, Dict[str, Any], List[Dict[str, Any]]],
        user_content: Union[str, Dict[str, Any], List[Dict[str, Any]]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        response_format_json: bool = False,
    ) -> str:
        kwargs = {
            "model": self.model_or_deployment,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format_json:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self.client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()


if __name__ == "__main__":
    llm = LLMClient.from_env()
    if llm:
        print(f"[LLM] provider={llm.provider}, target={llm.model_or_deployment}")
        try:
            reply = llm.chat(
                system_content="You are a test assistant. Answer briefly.",
                user_content="Say hello.",
                max_tokens=20,
                temperature=0.0,
            )
            print("[LLM] response:", reply)
        except Exception as e:
            print("[LLM] error:", e)
