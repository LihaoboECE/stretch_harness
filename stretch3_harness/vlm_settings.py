"""Shared reasoning and output settings for the VLM loop."""

import asyncio
import math
import os
import warnings

import httpx


class VlmRequestTimeout(Exception):
    """A model request exhausted its retries before any tool was dispatched."""


def request_timeout():
    raw = os.getenv("VLM_REQUEST_TIMEOUT_S", "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    except ValueError:
        pass
    raise ValueError(f"VLM_REQUEST_TIMEOUT_S must be finite and positive, got {raw!r}")


def _is_timeout(exc):
    # Providers may wrap an httpx timeout, including in an SDK APITimeoutError.
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException)):
            return True
        if type(exc).__name__ == "APITimeoutError":
            return True
        seen.add(id(exc))
        exc = exc.__cause__
    return False


async def bounded_request(request, seconds, label):
    """Retry inference only. External cancellation and non-timeout errors propagate."""
    for attempt in (1, 2):
        try:
            return await request() if seconds is None else await asyncio.wait_for(request(), timeout=seconds)
        except Exception as exc:
            if not _is_timeout(exc):
                raise
            if attempt == 2:
                raise VlmRequestTimeout(f"{label} timed out twice. No action dispatched.") from exc
            print(f"[{label}] VLM timeout. Retrying the same request once.", flush=True)


def request_settings(model, settings, *, wrist=False):
    """Build settings once per loop without mutating the caller's request body."""
    result = settings.copy()
    if "max_tokens" not in result:
        raw = os.getenv("VLM_MAX_TOKENS", "").strip() or "4096"
        try:
            limit = int(raw)
            if limit < 1:
                raise ValueError
        except ValueError:
            raise ValueError(f"VLM_MAX_TOKENS must be a positive integer, got {raw!r}") from None
        result["max_tokens"] = limit

    key = "VLM_REASONING_EFFORT"
    if wrist and os.getenv("VLM_WRIST_REASONING_EFFORT", "").strip():
        key = "VLM_WRIST_REASONING_EFFORT"
    effort = os.getenv(key, "").strip().lower()
    name = model.model_name.lower().rsplit("/", 1)[-1]
    if not effort:
        return result

    qwen4 = name.startswith("qwen4")
    levels = ("off", "none", "low", "high", "xhigh")
    if not qwen4:
        levels += ("minimal", "medium")
    if effort not in levels:
        raise ValueError(f"{key} must be one of {', '.join(levels)} for {model.model_name}, got {effort!r}")
    disabled = effort in ("off", "none")
    if qwen4:
        body = dict(result.get("extra_body") or {})
        template = dict(body.get("chat_template_kwargs") or {})
        template["reasoning_effort"] = "off" if disabled else effort
        body["chat_template_kwargs"] = template
        result["extra_body"] = body
        result.pop("openai_reasoning_effort", None)
        result.pop("thinking", None)
    elif model.system == "openai":
        # Keep the native field for reasoning models and compatible gateways.
        # Older GPT chat models reject this parameter altogether.
        if name.startswith(("gpt-4", "gpt-3.5")):
            return result
        profile = getattr(model, "profile", None)
        if disabled and getattr(profile, "thinking_always_enabled", False) is True:
            warnings.warn(f"{model.model_name} requires reasoning. Using low for {key}.", stacklevel=2)
            result["openai_reasoning_effort"] = "low"
        else:
            result["openai_reasoning_effort"] = "none" if disabled else effort
    else:
        result["thinking"] = False if disabled else effort
    return result
