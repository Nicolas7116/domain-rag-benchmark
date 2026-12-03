"""Adapter so RAGAS (0.2.x) uses our cached LLM client (ragbench.llm.LLM).

Every RAGAS call then goes through the same disk cache and token accounting as the rest of the
project: re-running an evaluation costs nothing, and results are reproducible from the cache.

RAGAS sends the same prompt several times when it wants several samples (ResponseRelevancy asks
for `strictness` = 3 questions per answer). Repeated identical prompts are numbered in the order
they arrive and the number is passed as the cache salt, so each sample has its own cache entry.
"""
from __future__ import annotations

import asyncio
import threading
import typing as t
from collections import Counter

from langchain_core.outputs import Generation, LLMResult
from ragas.llms.base import BaseRagasLLM

from .llm import LLM


class CachedRagasLLM(BaseRagasLLM):
    def __init__(self, llm: LLM, system: str = ""):
        super().__init__()
        self.llm = llm
        self.system = system
        self._seen = Counter()
        self._lock = threading.Lock()

    def _one(self, text: str) -> str:
        with self._lock:
            k = self._seen[text]
            self._seen[text] += 1
        return self.llm.complete_full(self.system, text, salt=k if k else None)["text"]

    def generate_text(self, prompt, n: int = 1, temperature: float = 1e-8,
                      stop: t.Optional[t.List[str]] = None, callbacks=None) -> LLMResult:
        text = prompt.to_string()
        return LLMResult(generations=[[Generation(text=self._one(text)) for _ in range(n)]])

    async def agenerate_text(self, prompt, n: int = 1, temperature: t.Optional[float] = None,
                             stop: t.Optional[t.List[str]] = None, callbacks=None) -> LLMResult:
        text = prompt.to_string()
        outs = await asyncio.gather(*[asyncio.to_thread(self._one, text) for _ in range(n)])
        return LLMResult(generations=[[Generation(text=o) for o in outs]])

    def is_finished(self, response: LLMResult) -> bool:
        return all(g.text.strip() for gens in response.generations for g in gens)
