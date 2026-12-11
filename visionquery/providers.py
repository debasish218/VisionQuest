import base64
import hashlib
import json
import os
import re
from time import sleep
from typing import Literal, Protocol, TypeVar

import httpx
from pydantic import BaseModel, Field

from .config import SettingsModel

Response = TypeVar("Response", bound=BaseModel)


class TextProvider(Protocol):
    def complete(self, prompt: str, schema: type[Response]) -> Response: ...


class VisionProvider(Protocol):
    def complete(self, prompt: str, schema: type[Response], images: tuple[bytes, ...]) -> Response: ...


class Finding(SettingsModel):
    status: Literal["detected", "not_detected", "uncertain", "unsupported"]
    frame_indexes: list[int] = Field(default_factory=list, max_length=16)
    explanation: str = Field(min_length=1, max_length=400)


class ProviderError(RuntimeError):
    pass


class Provider:
    def __init__(self, kind, settings, db, *, vision=False):
        self.kind, self.settings, self.db = kind, settings, db
        self.vision = vision
        self.model = (
            (settings.ollama_vision if vision else settings.ollama_text)
            if kind == "ollama"
            else (settings.gemini_model)
        )
        self.usage = dict(calls=0, cache_hits=0, input_tokens=0, output_tokens=0)

    def complete(self, prompt, schema, images=()):
        headers = {}
        if self.kind == "gemini":
            if not self.settings.allow_cloud_video:
                raise ProviderError("Enable allow_cloud_video to use Gemini")
            key = os.getenv("GEMINI_API_KEY")
            if not self.model or not key:
                raise ProviderError("Configure gemini_model and GEMINI_API_KEY")
            if not re.fullmatch(r"[A-Za-z0-9._-]+", self.model):
                raise ProviderError("Invalid Gemini model ID")
            headers["x-goog-api-key"] = key
        encoded = [base64.b64encode(item).decode("ascii") for item in images]
        shape = schema.model_json_schema()
        config = (
            self.kind,
            self.model,
            self.settings.model_revision,
            self.settings.ollama_url,
            prompt,
            shape,
            [hashlib.sha256(item).hexdigest() for item in images],
        )
        fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        cached = self.db.one("SELECT response FROM provider_cache WHERE key=?", (fingerprint,))
        if cached:
            result = schema.model_validate_json(cached["response"])
            self.usage["cache_hits"] += 1
            return result
        if self.kind == "ollama":
            url = f"{self.settings.ollama_url.rstrip('/')}/api/chat"
            message = {"role": "user", "content": prompt}
            if encoded:
                message["images"] = encoded
            payload = {
                "model": self.model,
                "messages": [message],
                "format": shape,
                "stream": False,
                "keep_alive": 0,
                "options": {"temperature": 0, "num_thread": self.settings.cpu_threads, "num_predict": 320},
            }
            if not self.vision:
                payload["think"] = False
        else:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            parts = [
                {"text": prompt},
                *[{"inlineData": {"mimeType": "image/jpeg", "data": item}} for item in encoded],
            ]
            payload = {
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": shape,
                    "temperature": 0,
                },
            }
        with httpx.Client(timeout=self.settings.provider_timeout, trust_env=False) as client:
            for attempt in range(3):
                self.usage["calls"] += 1
                try:
                    response = client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                    break
                except httpx.HTTPStatusError as error:
                    status = error.response.status_code
                    if status not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                        raise ProviderError(f"{self.kind} returned HTTP {status}") from None
                    delay = error.response.headers.get("retry-after", "")
                    sleep(min(20, max(2**attempt, int(delay) if delay.isdigit() else 0)))
                except httpx.RequestError:
                    if attempt == 2:
                        raise ProviderError(f"{self.kind} connection failed or timed out") from None
                    sleep(2**attempt)
        try:
            if self.kind == "ollama":
                text = data["message"]["content"]
                input_tokens = data.get("prompt_eval_count", 0)
                output_tokens = data.get("eval_count", 0)
            else:
                text = "".join(part.get("text", "") for part in data["candidates"][0]["content"]["parts"])
                usage = data.get("usageMetadata", {})
                input_tokens, output_tokens = (
                    usage.get("promptTokenCount", 0),
                    (usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)),
                )
            self.usage["input_tokens"] += input_tokens
            self.usage["output_tokens"] += output_tokens
            result = schema.model_validate_json(text)
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError(f"{self.kind} did not return the required evidence schema") from None
        self.db.execute(
            "INSERT OR REPLACE INTO provider_cache VALUES (?,?)", (fingerprint, result.model_dump_json())
        )
        return result

    def metrics(self):
        inp, out = self.settings.vlm_input_usd_per_million, self.settings.vlm_output_usd_per_million
        cost = None
        if self.kind == "gemini" and inp is not None and out is not None:
            cost = (self.usage["input_tokens"] * inp + self.usage["output_tokens"] * out) / 1e6
        return dict(self.usage, provider=self.kind, model=self.model, estimated_cost_usd=cost)
