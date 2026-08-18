"""
LLM abstraction layer. Two free providers are supported out of the box:

  - "groq"   : hosted, free-tier API (https://console.groq.com). Fast
               Llama-3.1 inference. Needs GROQ_API_KEY env var.
  - "ollama" : fully local inference, NO API key at all. Needs the
               Ollama app running on the host machine with a model pulled
               (e.g. `ollama pull llama3.2`).

Swap providers purely via the LLM_PROVIDER env var — no code changes.
"""
import json
import logging
from typing import List, Dict, AsyncGenerator

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a document question-answering assistant. Answer the user's "
    "question using ONLY the information in the provided context excerpts. "
    "If the answer is not contained in the context, respond exactly with: "
    "\"I cannot answer this question based on the provided document.\" "
    "Do not use outside knowledge. Do not make anything up. Be concise."
)


def _build_prompt(question: str, context_chunks: List[Dict]) -> str:
    context_text = "\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in context_chunks
    )
    return (
        f"Context excerpts from the document:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the context above."
    )


class LLMService:
    def __init__(self):
        self.provider = settings.LLM_PROVIDER

    async def answer(self, question: str, context_chunks: List[Dict], history: List[Dict] = None) -> str:
        if not context_chunks:
            return "I cannot answer this question based on the provided document."

        messages = self._build_messages(question, context_chunks, history)

        if self.provider == "groq":
            return await self._call_groq(messages)
        elif self.provider == "ollama":
            return await self._call_ollama(messages)
        else:
            raise ValueError(f"Unknown LLM_PROVIDER: {self.provider}")

    async def answer_stream(self, question: str, context_chunks: List[Dict], history: List[Dict] = None) -> AsyncGenerator[str, None]:
        if not context_chunks:
            yield "I cannot answer this question based on the provided document."
            return

        messages = self._build_messages(question, context_chunks, history)

        if self.provider == "groq":
            async for token in self._stream_groq(messages):
                yield token
        elif self.provider == "ollama":
            async for token in self._stream_ollama(messages):
                yield token
        else:
            raise ValueError(f"Unknown LLM_PROVIDER: {self.provider}")

    def _build_messages(self, question, context_chunks, history):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)  # [{"role": "user"/"assistant", "content": "..."}]
        messages.append({"role": "user", "content": _build_prompt(question, context_chunks)})
        return messages

    # ---------------- Groq ----------------
    async def _call_groq(self, messages: List[Dict]) -> str:
        if not settings.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Get a free key at https://console.groq.com "
                "and set it in your .env file, or switch LLM_PROVIDER=ollama for a "
                "fully local, keyless setup."
            )
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {settings.GROQ_API_KEY}"}
        payload = {"model": settings.GROQ_MODEL, "messages": messages, "temperature": 0.1}

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    async def _stream_groq(self, messages: List[Dict]) -> AsyncGenerator[str, None]:
        if not settings.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set.")
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {settings.GROQ_API_KEY}"}
        payload = {"model": settings.GROQ_MODEL, "messages": messages, "temperature": 0.1, "stream": True}

        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[len("data: "):]
                    if data.strip() == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk["choices"][0]["delta"].get("content")
                    if delta:
                        yield delta

    # ---------------- Ollama ----------------
    async def _call_ollama(self, messages: List[Dict]) -> str:
        url = f"{settings.OLLAMA_BASE_URL}/api/chat"
        payload = {"model": settings.OLLAMA_MODEL, "messages": messages, "stream": False}
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()

    async def _stream_ollama(self, messages: List[Dict]) -> AsyncGenerator[str, None]:
        url = f"{settings.OLLAMA_BASE_URL}/api/chat"
        payload = {"model": settings.OLLAMA_MODEL, "messages": messages, "stream": True}
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    content = chunk.get("message", {}).get("content")
                    if content:
                        yield content


llm_service = LLMService()
