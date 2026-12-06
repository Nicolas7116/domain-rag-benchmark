"""One interface for the LLM backends (Azure OpenAI / Foundry, Gemini, Ollama), with a disk cache.

Every call is cached in data/cache/llm/, keyed by a hash of (backend, model, settings, prompts).
Re-running a script therefore costs nothing, and results are reproducible from the cache even if
the provider changes the model later. Token usage is stored with each answer, so cost can be
summed afterwards.

Keys and endpoints come from .env (never from code or configs):
  azure:   AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, optional AZURE_OPENAI_API_VERSION
           (without an API version the OpenAI-compatible v1 endpoint <endpoint>/openai/v1/ is used)
  gemini:  GEMINI_API_KEY
  ollama:  nothing (local server at http://localhost:11434)
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from .data import DATA

LLM_CACHE = DATA / "cache" / "llm"


def _load_env():
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    except ImportError:
        pass


class LLM:
    """llm = LLM(backend="azure", model="<deployment name>"); text = llm.complete(system, user)

    temperature: 0 by default; None leaves it out (some newer reasoning models reject it).
    max_tokens:  output limit (for reasoning models it also covers the hidden reasoning tokens).
    rpm:         optional cap on requests per minute (free tiers); calls are spaced accordingly.
    """

    def __init__(self, backend: str, model: str, temperature: float | None = 0.0,
                 max_tokens: int = 800, rpm: float | None = None, num_ctx: int | None = None,
                 retries: int = 6, reasoning_effort: str | None = None):
        if backend not in ("azure", "gemini", "ollama"):
            raise ValueError(f"unknown backend {backend}")
        self.backend, self.model = backend, model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self.num_ctx = num_ctx  # ollama context window
        self.retries = retries
        self.reasoning_effort = reasoning_effort  # azure reasoning models (GPT-5 family): minimal/low/medium/high
        self._client = None
        self._last_call = 0.0
        self.calls = self.cache_hits = 0
        self.cache_only = False  # True: a reply not in the cache raises instead of calling the API
        LLM_CACHE.mkdir(parents=True, exist_ok=True)

    # ---- cache --------------------------------------------------------------------------------
    def _key(self, system: str, user: str, salt=None) -> str:
        blob = json.dumps({"backend": self.backend, "model": self.model, "temperature": self.temperature,
                           "max_tokens": self.max_tokens, "num_ctx": self.num_ctx,
                           **({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}),
                           **({"salt": salt} if salt is not None else {}),
                           "system": system, "user": user}, sort_keys=True)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def complete(self, system: str, user: str) -> str:
        return self.complete_full(system, user)["text"]

    def complete_full(self, system: str, user: str, salt=None) -> dict:
        """Returns {"text", "input_tokens", "output_tokens", "cached"}. `salt` only changes the cache
        key: repeated samples of the same prompt (e.g. RAGAS asks the same prompt 3 times) get
        separate cache entries instead of one copied answer."""
        path = LLM_CACHE / f"{self._key(system, user, salt)}.json"
        if path.exists():
            self.cache_hits += 1
            return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}
        if self.cache_only:
            raise RuntimeError("cache_only: this prompt is not in the LLM cache (no API call made)")
        t0 = time.time()
        out = self._call_with_retries(system, user)
        record = {"backend": self.backend, "model": self.model, **out,
                  "latency_s": round(time.time() - t0, 2),  # includes any retry waits
                  "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        os.replace(tmp, path)
        self.calls += 1
        return {**record, "cached": False}

    # ---- calls --------------------------------------------------------------------------------
    def _call_with_retries(self, system, user):
        delay = 5.0
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            try:
                return getattr(self, f"_call_{self.backend}")(system, user)
            except Exception as exc:  # rate limits and transient server errors: wait and retry
                msg = str(exc).lower()
                transient = any(s in msg for s in ("429", "rate", "quota", "overloaded", "timeout",
                                                   "temporarily", "503", "500", "502", "504",
                                                   "resource_exhausted", "unavailable"))
                if not transient or attempt == self.retries:
                    raise
                print(f"  LLM call failed ({str(exc)[:120]}); retrying in {delay:.0f}s", flush=True)
                time.sleep(delay)
                delay = min(delay * 2, 120)

    def _call_azure(self, system, user):
        if self._client is None:
            _load_env()
            from urllib.parse import urlparse

            # keep only scheme + host: the portal often shows a full URL such as
            # https://<resource>.services.ai.azure.com/openai/v1/responses
            u = urlparse(os.environ["AZURE_OPENAI_ENDPOINT"].strip())
            endpoint = f"{u.scheme}://{u.netloc}"
            key = os.environ["AZURE_OPENAI_API_KEY"]
            version = os.environ.get("AZURE_OPENAI_API_VERSION")
            if version:
                from openai import AzureOpenAI

                self._client = AzureOpenAI(azure_endpoint=endpoint, api_key=key, api_version=version)
            else:
                from openai import OpenAI

                base = endpoint if endpoint.endswith("/openai/v1") else endpoint + "/openai/v1"
                self._client = OpenAI(base_url=base + "/", api_key=key)
        kwargs = {"model": self.model, "max_completion_tokens": self.max_tokens,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        r = self._client.chat.completions.create(**kwargs)
        u = r.usage
        if r.choices[0].finish_reason == "length" and not (r.choices[0].message.content or "").strip():
            print("  warning: empty reply, output limit reached (reasoning tokens count too); "
                  "raise max_tokens or lower reasoning_effort", flush=True)
        return {"text": (r.choices[0].message.content or "").strip(),
                "input_tokens": getattr(u, "prompt_tokens", None),
                "output_tokens": getattr(u, "completion_tokens", None)}

    def _call_gemini(self, system, user):
        from google.genai import types

        if self._client is None:
            _load_env()
            from google import genai

            self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        cfg = types.GenerateContentConfig(system_instruction=system, max_output_tokens=self.max_tokens,
                                          temperature=self.temperature)
        r = self._client.models.generate_content(model=self.model, contents=user, config=cfg)
        u = r.usage_metadata
        return {"text": (r.text or "").strip(),
                "input_tokens": getattr(u, "prompt_token_count", None),
                "output_tokens": getattr(u, "candidates_token_count", None)}

    def _call_ollama(self, system, user):
        import ollama

        options = {"num_predict": self.max_tokens}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        r = ollama.chat(model=self.model, options=options,
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": user}])
        return {"text": r["message"]["content"].strip(),
                "input_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count")}


def llm_from_config(c: dict) -> LLM:
    """Build an LLM from a config block {backend, model, temperature, max_tokens, rpm, num_ctx}."""
    return LLM(backend=c["backend"], model=c["model"], temperature=c.get("temperature", 0.0),
               max_tokens=c.get("max_tokens", 800), rpm=c.get("rpm"), num_ctx=c.get("num_ctx"),
               reasoning_effort=c.get("reasoning_effort"))
