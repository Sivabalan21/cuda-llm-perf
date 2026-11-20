"""Provider clients: one call = one sample. No vendor SDK except Anthropic's (lazy import).

Every client returns an LLMResponse with the final text, the reasoning text the
provider exposes (Gemini thought summaries, Anthropic summarized thinking, vLLM
reasoning_content), token usage and the raw JSON, so the cache keeps everything.
API keys come from the environment or the git-ignored .env and are never logged.
"""
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "llm" / "models.yaml"


class LLMError(RuntimeError):
    pass


class RetryableError(LLMError):
    def __init__(self, msg, wait_s=None):
        super().__init__(msg)
        self.wait_s = wait_s


@dataclass
class LLMResponse:
    text: str
    reasoning: str = ""
    input_tokens: int = 0
    output_tokens: int = 0          # includes reasoning tokens where the provider bills them as output
    reasoning_tokens: int = 0
    finish_reason: str = ""
    model_version: str = ""
    raw: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def load_models(path=MODELS):
    return yaml.safe_load(Path(path).read_text())


def load_env(path=ROOT / ".env"):
    """Read KEY=VALUE lines from .env into os.environ (existing variables win)."""
    p = Path(path)
    if not p.exists():
        return
    for ln in p.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def key_status(names=("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "VLLM_BASE_URL")):
    load_env()
    return {n: ("present" if os.environ.get(n) else "missing") for n in names}


def _need(name):
    load_env()
    v = os.environ.get(name)
    if not v:
        raise LLMError(f"{name} is not set (put it in .env)")
    return v


# ---------------------------------------------------------------- Gemini (REST)
def parse_gemini(js):
    cands = js.get("candidates") or []
    if not cands:
        fb = js.get("promptFeedback", {})
        raise LLMError(f"Gemini returned no candidates: {fb}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    thoughts = "".join(p.get("text", "") for p in parts if p.get("thought"))
    u = js.get("usageMetadata", {})
    reasoning_tokens = int(u.get("thoughtsTokenCount", 0) or 0)
    return LLMResponse(text=text, reasoning=thoughts, input_tokens=int(u.get("promptTokenCount", 0) or 0),
                       output_tokens=int(u.get("candidatesTokenCount", 0) or 0) + reasoning_tokens,
                       reasoning_tokens=reasoning_tokens, finish_reason=cands[0].get("finishReason", ""),
                       model_version=js.get("modelVersion", ""), raw=js)


class GeminiClient:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, cfg, timeout=600):
        self.cfg, self.timeout = cfg, timeout

    def complete(self, system, prompt, json_mode=True):
        gen = {"maxOutputTokens": self.cfg.get("max_output_tokens", 32768)}
        if self.cfg.get("temperature") is not None:
            gen["temperature"] = self.cfg["temperature"]
        if json_mode:
            gen["responseMimeType"] = "application/json"
        gen.update(self.cfg.get("generation_extra") or {})
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = requests.post(self.URL.format(model=self.cfg["model_id"]), json=body, timeout=self.timeout,
                          headers={"x-goog-api-key": _need("GEMINI_API_KEY"), "Content-Type": "application/json"})
        if r.status_code in (429, 500, 502, 503, 504):
            wait = None
            try:
                for d in r.json().get("error", {}).get("details", []):
                    if d.get("@type", "").endswith("RetryInfo"):
                        wait = float(str(d.get("retryDelay", "0s")).rstrip("s") or 0)
            except ValueError:
                pass
            raise RetryableError(f"Gemini HTTP {r.status_code}: {r.text[:300]}", wait)
        if r.status_code != 200:
            raise LLMError(f"Gemini HTTP {r.status_code}: {r.text[:500]}")
        return parse_gemini(r.json())

    def count_tokens(self, system, prompt):
        url = self.URL.format(model=self.cfg["model_id"]).replace(":generateContent", ":countTokens")
        body = {"contents": [{"role": "user", "parts": [{"text": (system + "\n\n" if system else "") + prompt}]}]}
        r = requests.post(url, json=body, timeout=60, headers={"x-goog-api-key": _need("GEMINI_API_KEY")})
        if r.status_code != 200:
            raise LLMError(f"Gemini countTokens HTTP {r.status_code}: {r.text[:300]}")
        return int(r.json().get("totalTokens", 0))


# ---------------------------------------------------------------- Anthropic (official SDK)
class AnthropicClient:
    """Claude Messages API. Thinking is adaptive (always on for Opus 5.5); summarized
    thinking is requested so the cache keeps the reasoning text. No server-side
    fallbacks: a fallback would silently swap the model under evaluation, so a
    refusal is recorded as a failure instead."""

    def __init__(self, cfg, timeout=900):
        self.cfg, self.timeout = cfg, timeout

    def complete(self, system, prompt, json_mode=True):
        try:
            import anthropic
        except ImportError as e:
            raise LLMError("pip install anthropic (only needed for the Anthropic tier)") from e
        client = anthropic.Anthropic(api_key=_need("ANTHROPIC_API_KEY"), timeout=self.timeout, max_retries=0)
        try:
            with client.messages.stream(
                model=self.cfg["model_id"], max_tokens=self.cfg.get("max_output_tokens", 32000),
                system=system or anthropic.NOT_GIVEN,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": self.cfg.get("effort", "high")},
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                msg = stream.get_final_message()
        except anthropic.RateLimitError as e:
            raise RetryableError(f"Anthropic rate limit: {e.message}",
                                 float(e.response.headers.get("retry-after", "30")))
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                raise RetryableError(f"Anthropic HTTP {e.status_code}: {e.message}")
            raise LLMError(f"Anthropic HTTP {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            raise RetryableError(f"Anthropic connection error: {e}")
        if msg.stop_reason == "refusal":
            raise LLMError(f"Anthropic refusal: {getattr(msg, 'stop_details', None)}")
        text = "".join(b.text for b in msg.content if b.type == "text")
        thinking = "".join(b.thinking for b in msg.content if b.type == "thinking")
        return LLMResponse(text=text, reasoning=thinking, input_tokens=msg.usage.input_tokens,
                           output_tokens=msg.usage.output_tokens, finish_reason=msg.stop_reason or "",
                           model_version=msg.model, raw=json.loads(msg.model_dump_json()))


# ---------------------------------------------------------------- OpenAI-compatible (vLLM)
def parse_openai_compat(js):
    ch = (js.get("choices") or [{}])[0]
    m = ch.get("message", {})
    u = js.get("usage", {}) or {}
    rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
    return LLMResponse(text=m.get("content") or "", reasoning=m.get("reasoning_content") or m.get("reasoning") or "",
                       input_tokens=int(u.get("prompt_tokens", 0) or 0),
                       output_tokens=int(u.get("completion_tokens", 0) or 0), reasoning_tokens=rt,
                       finish_reason=ch.get("finish_reason") or "", model_version=js.get("model", ""), raw=js)


class OpenAICompatClient:
    def __init__(self, cfg, timeout=900):
        self.cfg, self.timeout = cfg, timeout

    def complete(self, system, prompt, json_mode=True):
        base = _need(self.cfg.get("base_url_env", "VLLM_BASE_URL")).rstrip("/")
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.cfg["model_id"], "messages": msgs, "max_tokens": self.cfg.get("max_output_tokens", 16384)}
        if self.cfg.get("temperature") is not None:
            body["temperature"] = self.cfg["temperature"]
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if os.environ.get("VLLM_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['VLLM_API_KEY']}"
        try:
            r = requests.post(f"{base}/chat/completions", json=body, headers=headers, timeout=self.timeout)
        except requests.ConnectionError as e:
            raise RetryableError(f"connection error: {e}")
        if r.status_code in (429, 500, 502, 503, 504):
            raise RetryableError(f"HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code != 200:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
        return parse_openai_compat(r.json())


# ---------------------------------------------------------------- mock (tests / plumbing checks)
class MockClient:
    """Deterministic fake: returns `responder(system, prompt)` (a string)."""

    def __init__(self, cfg, responder=None):
        self.cfg, self.calls = cfg, 0
        self.responder = responder or (lambda s, p: "{}")

    def complete(self, system, prompt, json_mode=True):
        self.calls += 1
        return LLMResponse(text=self.responder(system, prompt), input_tokens=len(prompt) // 4, output_tokens=100,
                           finish_reason="STOP", model_version="mock")


PROVIDERS = {"gemini": GeminiClient, "anthropic": AnthropicClient, "openai_compat": OpenAICompatClient,
             "mock": MockClient}


def make_client(cfg):
    return PROVIDERS[cfg["provider"]](cfg)


def call_with_retries(client, system, prompt, json_mode=True, retries=5, base_wait=10.0, sleep=time.sleep):
    for attempt in range(retries + 1):
        try:
            return client.complete(system, prompt, json_mode)
        except RetryableError as e:
            if attempt == retries:
                raise
            sleep(e.wait_s if e.wait_s else base_wait * 2 ** attempt)
