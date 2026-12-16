"""One client for every LLM we compare. Gemini, Groq, Ollama and vLLM all speak the OpenAI
chat-completions protocol, so only the base URL, key and model name change."""
from __future__ import annotations

import json
import os
import re
import time

from openai import OpenAI

PROVIDERS = {  # name: (base_url, environment variable holding the key)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
    "vllm": ("http://localhost:8000/v1", None),
}


class LLM:
    def __init__(self, provider: str, model: str, temperature: float = 0.0, max_tokens: int = 400):
        base_url, key_env = PROVIDERS[provider]
        api_key = os.environ.get(key_env, "") if key_env else "not-needed"
        if not api_key:
            raise RuntimeError(f"{key_env} is not set: add it as an environment variable or a hosting secret")
        # The client's default is a 600 s wait per request plus 2 hidden retries: one hung request could stall a
        # question (or a web visitor) for 10+ minutes. 60 s per try, and the loop below does the retrying.
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=60, max_retries=0)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.seconds = 0.0

    def text(self, prompt: str) -> str:
        for attempt in range(6):  # retry on rate limits and timeouts with exponential backoff
            try:
                start = time.time()
                r = self.client.chat.completions.create(model=self.model, temperature=self.temperature,
                                                        max_tokens=self.max_tokens,
                                                        messages=[{"role": "user", "content": prompt}])
                self.seconds += time.time() - start
                break
            except Exception as e:
                # Retry only what can pass on a second try: rate limits (429), timeouts, 5xx, dropped
                # connections. A 4xx such as 403 (billing, a bad key) fails the same way every time.
                status = getattr(e, "status_code", None)
                if attempt == 5 or (status is not None and 400 <= status < 500 and status not in (408, 409, 429)):
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))  # 5, 10, 20, 40, 60 s: outlasts the free tier's ~35 s retry delay
        self.calls += 1
        if r.usage:
            self.prompt_tokens += r.usage.prompt_tokens or 0
            self.completion_tokens += r.usage.completion_tokens or 0
        return r.choices[0].message.content or ""

    def json(self, prompt: str) -> dict:
        """Ask for JSON and parse the first {...} block; returns {} if the model ignored the format."""
        raw = self.text(prompt + "\nReturn only the JSON object, with no other text.")
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            return json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            return {}

    def usage(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "seconds": round(self.seconds, 1)}
