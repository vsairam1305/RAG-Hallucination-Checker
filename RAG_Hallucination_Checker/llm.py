"""Unified LLM wrapper with automatic model fail-over.

Providers: LLM_PROVIDER is tried first (default: gemini), the other one is the backup.

Groq: the models in GROQ_MODELS are tried in order. When a model hits its rate / token limit it
is put on cool-down (for as long as Groq says) and the next model answers. Later calls skip
that model until its cool-down is over, so no time is wasted on a model that is already
exhausted. If EVERY model is limited, ask_llm waits for the shortest cool-down (up to
LLM_MAX_WAIT seconds) and retries, instead of crashing the whole run.

.env settings (all optional):
    GROQ_MODELS=openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b,openai/gpt-oss-safeguard-20b
    GEMINI_MODEL=gemini-3.8-flash
    LLM_PROVIDER=groq          # which provider to try first
    LLM_TIMEOUT=30             # seconds per request
    LLM_MAX_WAIT=120           # longest time to wait when everything is rate-limited
    LLM_MAX_ROUNDS=3           # how many times to wait and retry
"""
import os
import re
import time
from collections import Counter

from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-safeguard-20b",
]


def _groq_models() -> list[str]:
    raw = os.getenv("GROQ_MODELS", "")
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or list(DEFAULT_GROQ_MODELS)


GROQ_MODELS = _groq_models()

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "30"))
MAX_WAIT = float(os.getenv("LLM_MAX_WAIT", "120"))
MAX_ROUNDS = int(os.getenv("LLM_MAX_ROUNDS", "3"))


class RateLimited(Exception):
    """Every model of a provider is cooling down. `wait` = seconds until the first one is back."""

    def __init__(self, message: str, wait: float):
        super().__init__(message)
        self.wait = wait


# ---------------------------------------------------------------- bookkeeping
_blocked_until: dict[str, float] = {}   # "groq/model" or "gemini" -> time when usable again
_reason: dict[str, str] = {}            # why it is blocked: rate_limit | gone | transient
_usage: Counter = Counter()             # how many answers each model gave
_last_used = None


def _block(key: str, seconds: float, reason: str) -> None:
    _blocked_until[key] = time.time() + seconds
    _reason[key] = reason


def _remaining(key: str) -> float:
    return max(0.0, _blocked_until.get(key, 0.0) - time.time())


def _note_use(key: str) -> None:
    global _last_used
    _usage[key] += 1
    if key != _last_used:
        print(f"[llm] now answering with {key}")
        _last_used = key


def usage_summary() -> dict:
    """How many answers came from each model (so you can report which models were used)."""
    return dict(_usage)


def _fmt(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return (f"{h}h" if h else "") + (f"{m}m" if m else "") + (f"{s}s" if s or not (h or m) else "")


# ---------------------------------------------------------------- error handling
def _status(err: Exception):
    return getattr(err, "status_code", None) or getattr(err, "code", None)


def _classify(err: Exception) -> str:
    code = _status(err)
    text = str(err).lower()
    if code == 429 or "rate limit" in text or "rate_limit" in text or "resource_exhausted" in text:
        return "rate_limit"
    if code in (401, 403):
        return "auth"
    if code == 404:
        return "gone"          # model removed or no access
    return "transient"         # timeouts, connection problems, 5xx, bad request for this model


_UNIT = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def _retry_seconds(err: Exception) -> float:
    """How long the provider says we must wait (header, message text, or a 60 s default)."""
    try:
        header = err.response.headers.get("retry-after")
        if header:
            return float(header)
    except Exception:
        pass
    text = str(err)
    m = re.search(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s)\s*)+)", text, re.I)
    if m:
        return sum(float(v) * _UNIT[u.lower()]
                   for v, u in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1), re.I))
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", text)
    if m:
        return float(m.group(1))
    return 60.0


def _clean(text) -> str:
    """Remove <think>...</think> blocks that some reasoning models put in the answer."""
    if not text:
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()


# ---------------------------------------------------------------- providers
def _call_gemini(prompt: str, system: str) -> str:
    left = _remaining("gemini")
    if left > 0 and _reason.get("gemini") == "rate_limit":
        raise RateLimited("Gemini is rate-limited", left)

    from google import genai
    from google.genai import types

    try:
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,
                http_options=types.HttpOptions(timeout=int(TIMEOUT * 1000)),
            ),
        )
        text = _clean(resp.text)
        if not text:
            raise RuntimeError("Gemini returned an empty response")
    except Exception as e:
        if _classify(e) == "rate_limit":
            wait = _retry_seconds(e) + 1
            _block("gemini", wait, "rate_limit")
            raise RateLimited(f"Gemini hit its limit (back in ~{_fmt(wait)})", wait) from e
        raise
    _note_use(f"gemini/{GEMINI_MODEL}")
    return text


def _call_groq(prompt: str, system: str) -> str:
    from groq import Groq

    # max_retries=0: we switch model immediately instead of letting the SDK wait and retry
    client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=TIMEOUT, max_retries=0)
    waits, problems = [], []

    for model in GROQ_MODELS:
        key = f"groq/{model}"
        left = _remaining(key)
        if left > 0:                       # still cooling down / removed: skip silently
            if _reason.get(key) == "rate_limit":
                waits.append(left)
            continue
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                temperature=0,
            )
            text = _clean(resp.choices[0].message.content)
            if not text:
                raise RuntimeError("empty response")
        except Exception as e:
            kind = _classify(e)
            if kind == "rate_limit":
                wait = _retry_seconds(e) + 1
                _block(key, wait, "rate_limit")
                waits.append(wait)
                print(f"[llm] {key} hit its limit (back in ~{_fmt(wait)}); trying the next model")
            elif kind == "auth":
                print(f"[llm] Groq rejected the API key ({e}); not trying other Groq models")
                raise                       # same key for every model, so stop here
            elif kind == "gone":
                _block(key, 24 * 3600, "gone")
                print(f"[llm] {key} is not available to you; skipping it for this session")
            else:
                _block(key, 10, "transient")
                print(f"[llm] {key} failed ({type(e).__name__}: {str(e)[:120]}); trying the next model")
            problems.append(f"{key}: {type(e).__name__}")
            continue
        _note_use(key)
        return text

    if waits:
        raise RateLimited("every Groq model is rate-limited", min(waits))
    raise RuntimeError("no Groq model could answer (" + "; ".join(problems) + ")")


# ---------------------------------------------------------------- public API
def ask_llm(prompt: str, system: str = "You are a helpful assistant.") -> str:
    order = ["gemini", "groq"]
    if os.getenv("LLM_PROVIDER", "gemini").lower() == "groq":
        order.reverse()
    calls = {"gemini": _call_gemini, "groq": _call_groq}

    last_err = None
    for attempt in range(MAX_ROUNDS + 1):
        waits = []
        for name in order:
            try:
                return calls[name](prompt, system)
            except RateLimited as e:
                last_err = e
                waits.append(e.wait)
                print(f"[llm] {name}: {e}")
            except Exception as e:
                last_err = e
                print(f"[llm] {name} failed: {e}")

        # Everything failed. If it was only rate limits and the wait is reasonable, wait and retry.
        if waits and attempt < MAX_ROUNDS and min(waits) <= MAX_WAIT:
            pause = min(waits) + 0.5
            print(f"[llm] all models are rate-limited; waiting {_fmt(pause)} then retrying "
                  f"({attempt + 1}/{MAX_ROUNDS})")
            time.sleep(pause)
            continue
        if waits:
            raise RuntimeError(
                f"All models are rate-limited. The first one is available again in ~{_fmt(min(waits))}. "
                f"Run again later (daily limits reset), or add more models in GROQ_MODELS."
            )
        break
    raise RuntimeError(f"All LLM providers failed. Last error: {last_err}")


if __name__ == "__main__":
    print("Groq models, in order:", GROQ_MODELS)
    print("Answer:", ask_llm("Reply with the single word OK."))
    print("Models used:", usage_summary())