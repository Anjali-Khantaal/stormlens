"""Provider-agnostic structured-output client (no parsing workarounds).

- provider "openai": any OpenAI-compatible /chat/completions endpoint with response_format=json_schema
  (OpenAI, Azure OpenAI, OpenRouter, vLLM, recent Ollama, Together, ...).
- provider "anthropic": the Messages API with a single forced tool whose input_schema is the output schema.

Responses are cached on disk by a hash of the full request, so re-running an evaluation is free and
exactly reproducible. Latency and token usage are recorded.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import BaseModel, ValidationError


@dataclass
class LLMResult:
    parsed: BaseModel | None
    raw: str
    error: str | None
    latency_s: float
    input_tokens: int | None
    output_tokens: int | None
    cached: bool


class LLMClient:
    def __init__(self, provider: str, model: str, base_url: str | None = None, api_key: str | None = None,
                 cache_dir: str | Path = ".cache/llm", temperature: float = 0.0, max_tokens: int = 4000,
                 transport: httpx.BaseTransport | None = None):
        if provider not in ("openai", "anthropic"):
            raise ValueError("provider must be 'openai' (any OpenAI-compatible endpoint) or 'anthropic'")
        self.provider, self.model, self.temperature, self.max_tokens = provider, model, temperature, max_tokens
        default = "https://api.openai.com/v1" if provider == "openai" else "https://api.anthropic.com/v1"
        self.base_url = (base_url or default).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY") \
            or os.getenv("MODEL_API_KEY")
        self.http = httpx.Client(timeout=180, transport=transport)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)

    def _request(self, system: str, user: str, schema_name: str, schema: dict) -> tuple[str, dict, dict]:
        if self.provider == "openai":
            body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": schema_name, "strict": True, "schema": schema}}}
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            return f"{self.base_url}/chat/completions", body, headers
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "system": system, "messages": [{"role": "user", "content": user}],
                "tools": [{"name": schema_name, "description": "Return the structured result.",
                           "input_schema": schema}],
                "tool_choice": {"type": "tool", "name": schema_name}}
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                   "x-api-key": self.api_key or ""}
        return f"{self.base_url}/messages", body, headers

    def _content(self, data: dict) -> tuple[str, int | None, int | None]:
        if self.provider == "openai":
            msg = data["choices"][0]["message"]
            usage = data.get("usage", {})
            if msg.get("refusal"):
                raise RuntimeError(f"model refused: {msg['refusal']}")
            return msg.get("content") or "", usage.get("prompt_tokens"), usage.get("completion_tokens")
        usage = data.get("usage", {})
        for block in data.get("content", []):
            if block.get("type") == "tool_use":
                return json.dumps(block["input"]), usage.get("input_tokens"), usage.get("output_tokens")
        raise RuntimeError("no tool_use block in response")

    def structured(self, system: str, user: str, output: type[BaseModel], schema: dict) -> LLMResult:
        url, body, headers = self._request(system, user, output.__name__, schema)
        key = hashlib.sha256(json.dumps({"url": url, "body": body}, sort_keys=True).encode()).hexdigest()
        path = self.cache / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            return self._finish(rec["raw"], output, rec["latency_s"], rec.get("in"), rec.get("out"), True)
        start = time.monotonic()
        for attempt in range(4):
            r = self.http.post(url, json=body, headers=headers)
            if r.status_code in (429, 500, 502, 503, 529):
                time.sleep(2 ** attempt * 2)
                continue
            break
        latency = time.monotonic() - start
        if r.status_code >= 400:
            return LLMResult(None, r.text, f"HTTP {r.status_code}", latency, None, None, False)
        try:
            raw, tin, tout = self._content(r.json())
        except Exception as exc:  # noqa: BLE001 - provider-specific shapes
            return LLMResult(None, r.text, str(exc), latency, None, None, False)
        path.write_text(json.dumps({"raw": raw, "latency_s": latency, "in": tin, "out": tout}))
        return self._finish(raw, output, latency, tin, tout, False)

    @staticmethod
    def _finish(raw, output, latency, tin, tout, cached) -> LLMResult:
        try:
            return LLMResult(output.model_validate_json(raw), raw, None, latency, tin, tout, cached)
        except ValidationError as exc:
            return LLMResult(None, raw, f"schema: {exc.errors()[:3]}", latency, tin, tout, cached)
