"""Record every model request of one pipeline run, including failed ones."""

import threading
from collections import deque
from contextlib import contextmanager
from time import monotonic, sleep

from tau2.utils import llm_utils

_local = threading.local()
_original = None

# The course key allows 60 requests a minute. Stay below it.
REQUESTS_PER_MINUTE = 55
_sent = deque()
_lock = threading.Lock()


def throttle():
    """Wait for a free slot and return the seconds spent waiting."""
    began = monotonic()
    with _lock:
        while len(_sent) >= REQUESTS_PER_MINUTE:
            sleep(max(0.0, _sent[0] + 60 - monotonic()))
            while _sent and monotonic() - _sent[0] >= 60:
                _sent.popleft()
        _sent.append(monotonic())
    return monotonic() - began


def _get(obj, *path):
    for key in path:
        if obj is None:
            return None
        obj = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    return obj


def read_usage(response):
    """Token counts as billed: cached tokens are a part of input tokens."""
    usage = _get(response, "usage")
    prompt, completion = _get(usage, "prompt_tokens"), _get(usage, "completion_tokens")
    if prompt is None or completion is None:
        return {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
    cached = (
        _get(usage, "prompt_tokens_details", "cached_tokens")
        or _get(usage, "prompt_cache_hit_tokens")
        or _get(usage, "cache_read_input_tokens")
        or 0
    )
    return {"input_tokens": prompt, "output_tokens": completion, "cached_tokens": cached}


def read_billing(response):
    """Cost and upstream route that the gateway reports for one request, if it does."""
    headers = _get(response, "_hidden_params", "additional_headers") or {}
    cost = headers.get("llm_provider-x-litellm-response-cost")
    return {
        "billed_usd": None if cost is None else float(cost),
        "route": headers.get("llm_provider-x-litellm-model-name"),
        "provider": _get(response, "provider"),
    }


def read_reply(response):
    """Shape of the reply, without its text. Explains protocol errors later."""
    choice = (_get(response, "choices") or [None])[0]
    message = _get(choice, "message")
    return {
        "response_model": _get(response, "model"),
        "finish_reason": _get(choice, "finish_reason"),
        "tool_calls": None if message is None else len(_get(message, "tool_calls") or []),
        "has_text": None if message is None else bool((_get(message, "content") or "").strip()),
    }


def _recording(*args, **kwargs):
    log = getattr(_local, "log", None)
    if log is None:
        return _original(*args, **kwargs)
    entry = {"stage": _local.stage, "throttle_seconds": round(throttle(), 3)}
    started = monotonic()
    try:
        response = _original(*args, **kwargs)
    except Exception as error:
        entry.update(ok=False, error=type(error).__name__, **read_usage(None))
        entry.update(**read_billing(None), **read_reply(None))
        raise
    else:
        entry.update(ok=True, error=None, **read_usage(response))
        entry.update(**read_billing(response), **read_reply(response))
        return response
    finally:
        entry["seconds"] = round(monotonic() - started, 3)
        log.append(entry)


def install():
    """Wrap the single LiteLLM entry point used by tau2 and by the draft step."""
    global _original
    if llm_utils.completion is not _recording:
        _original = llm_utils.completion
        llm_utils.completion = _recording


@contextmanager
def capture():
    """Collect the calls made by the current thread."""
    _local.log, _local.stage = [], "context"
    try:
        yield _local.log
    finally:
        _local.log = None


def set_stage(name):
    _local.stage = name
