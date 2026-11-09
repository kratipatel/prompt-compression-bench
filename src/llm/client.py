"""LLM client (Person 3).

One function, ``call_llm(prompt)``, used by ``run_pipeline.py``.

Works with any OpenAI-compatible endpoint, so "whichever model you can access
cheaply" is just env/config:

    OpenAI      LLM_BASE_URL unset                                   model e.g. gpt-4o-mini
    Groq        LLM_BASE_URL=https://api.groq.com/openai/v1          model e.g. llama-3.1-8b-instant
    Gemini      LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/   (free tier, default)
    OpenRouter  LLM_BASE_URL=https://openrouter.ai/api/v1
    Ollama      LLM_BASE_URL=http://localhost:11434/v1  LLM_API_KEY=ollama

Env vars (.env is loaded automatically):
    LLM_API_KEY    required
    LLM_BASE_URL   optional
    LLM_MODEL      optional, overrides ``model`` in configs/experiment.yaml

Returned dict (keys are what run_pipeline.py reads):
    answer, in_tokens, out_tokens, time_s
plus ``retries`` (extra, ignored by the runner).

``time_s`` is the wall time of the *successful* request only. Backoff sleeps
and failed attempts are excluded so latency is comparable across ratios.
"""
import os
import random
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

_cfg = None
_client = None
# Some newer models reject ``max_tokens`` / ``temperature``. We learn this from
# the first 400 error and remember it for the rest of the run.
_param_state = {"use_max_completion_tokens": False, "send_temperature": True}
_last_request_start = 0.0


def _config():
    global _cfg
    if _cfg is None:
        with open(ROOT / "configs" / "experiment.yaml", encoding="utf-8") as f:
            _cfg = yaml.safe_load(f)
    return _cfg


def _model_name():
    model = os.getenv("LLM_MODEL") or _config().get("model")
    if not model or model.startswith("FILL_IN"):
        raise RuntimeError(
            "No model set. Put a real model name in configs/experiment.yaml "
            "(key: model) or set LLM_MODEL in .env.")
    return model


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        key = os.getenv("LLM_API_KEY")
        if not key:
            raise RuntimeError("LLM_API_KEY is not set (copy .env.example to .env).")
        _client = OpenAI(
            api_key=key,
            base_url=os.getenv("LLM_BASE_URL") or None,
            timeout=float(_config().get("request_timeout_s", 60)),
            max_retries=0,  # we do our own retry so timing stays clean
        )
    return _client


def _retryable_types():
    import openai
    return (openai.RateLimitError, openai.APIConnectionError,
            openai.APITimeoutError, openai.InternalServerError)


def _build_kwargs(prompt):
    cfg = _config()
    kw = {
        "model": _model_name(),
        "messages": [{"role": "user", "content": prompt}],
    }
    limit = int(cfg.get("max_output_tokens", 256))
    kw["max_completion_tokens" if _param_state["use_max_completion_tokens"]
       else "max_tokens"] = limit
    if _param_state["send_temperature"]:
        kw["temperature"] = float(cfg.get("temperature", 0))
    return kw


def _adapt_to_bad_request(err):
    """Return True if we changed a parameter and the call should be retried."""
    msg = str(err).lower()
    if "max_completion_tokens" in msg and not _param_state["use_max_completion_tokens"]:
        _param_state["use_max_completion_tokens"] = True
        return True
    if "temperature" in msg and _param_state["send_temperature"]:
        _param_state["send_temperature"] = False
        return True
    return False


def _throttle():
    """Space requests by llm_min_interval_s (free tiers have per-minute caps).
    Happens before the timer starts, so it never inflates time_s."""
    global _last_request_start
    gap = float(_config().get("llm_min_interval_s", 0) or 0)
    wait = _last_request_start + gap - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request_start = time.monotonic()


def call_llm(prompt: str) -> dict:
    import openai

    cfg = _config()
    max_retries = int(cfg.get("llm_max_retries", 6))
    base_delay = float(cfg.get("llm_backoff_base_s", 2.0))
    client = _get_client()
    retryable = _retryable_types()

    retries = 0
    adapted = 0
    while True:
        kwargs = _build_kwargs(prompt)
        _throttle()
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - t0
            break
        except openai.BadRequestError as e:
            # Fix unsupported params once; anything else (e.g. context too
            # long) is a real error for this sample and bubbles up so the
            # runner logs it and moves on.
            if adapted < 2 and _adapt_to_bad_request(e):
                adapted += 1
                continue
            raise
        except retryable as e:
            if retries >= max_retries:
                raise
            delay = min(60.0, base_delay * (2 ** retries)) * (0.5 + random.random())
            # Honour Retry-After when the provider sends it.
            ra = getattr(getattr(e, "response", None), "headers", {}).get("retry-after")
            try:
                if ra:
                    delay = max(delay, float(ra))
            except (TypeError, ValueError):
                pass
            retries += 1
            time.sleep(delay)

    answer = (resp.choices[0].message.content or "").strip()
    usage = getattr(resp, "usage", None)
    in_tokens = getattr(usage, "prompt_tokens", None)
    out_tokens = getattr(usage, "completion_tokens", None)
    if in_tokens is None:  # provider omitted usage; rough fallback
        in_tokens = len(prompt.split())
    if out_tokens is None:
        out_tokens = len(answer.split())

    return {
        "answer": answer,
        "in_tokens": int(in_tokens),
        "out_tokens": int(out_tokens),
        "time_s": round(elapsed, 4),
        "retries": retries,
    }
