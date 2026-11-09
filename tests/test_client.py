import types
import openai
import pytest
from src.llm import client


def _resp(text="hi", pt=11, ct=3):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))],
        usage=types.SimpleNamespace(prompt_tokens=pt, completion_tokens=ct))


class FakeCompletions:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _install(monkeypatch, script):
    comp = FakeCompletions(script)
    fake = types.SimpleNamespace(chat=types.SimpleNamespace(completions=comp))
    monkeypatch.setattr(client, "_client", fake)
    monkeypatch.setattr(client, "_cfg", {"model": "m", "temperature": 0, "max_output_tokens": 50,
                                         "llm_max_retries": 3, "llm_backoff_base_s": 0.0})
    monkeypatch.setattr(client, "_param_state", {"use_max_completion_tokens": False, "send_temperature": True})
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    return comp


def _err(cls, status, msg="boom"):
    # duck-typed response so the test doesn't depend on the installed httpx flavour
    resp = types.SimpleNamespace(request=types.SimpleNamespace(), status_code=status, headers={})
    return cls(msg, response=resp, body=None)


def test_basic_shape_and_params(monkeypatch):
    comp = _install(monkeypatch, [_resp(" ans \n")])
    out = client.call_llm("prompt")
    assert out["answer"] == "ans"
    assert (out["in_tokens"], out["out_tokens"]) == (11, 3)
    assert out["time_s"] >= 0 and out["retries"] == 0
    kw = comp.calls[0]
    assert kw["temperature"] == 0 and kw["max_tokens"] == 50 and kw["model"] == "m"


def test_retries_on_rate_limit_then_succeeds(monkeypatch):
    comp = _install(monkeypatch, [_err(openai.RateLimitError, 429), _err(openai.RateLimitError, 429), _resp()])
    out = client.call_llm("p")
    assert out["retries"] == 2 and len(comp.calls) == 3


def test_gives_up_after_max_retries(monkeypatch):
    _install(monkeypatch, [_err(openai.RateLimitError, 429)] * 4)
    with pytest.raises(openai.RateLimitError):
        client.call_llm("p")


def test_non_retryable_raises_immediately(monkeypatch):
    comp = _install(monkeypatch, [_err(openai.AuthenticationError, 401)])
    with pytest.raises(openai.AuthenticationError):
        client.call_llm("p")
    assert len(comp.calls) == 1


def test_adapts_to_max_completion_tokens_and_temperature(monkeypatch):
    e1 = _err(openai.BadRequestError, 400, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.")
    e2 = _err(openai.BadRequestError, 400, "Unsupported value: 'temperature' does not support 0")
    comp = _install(monkeypatch, [e1, e2, _resp()])
    client.call_llm("p")
    last = comp.calls[-1]
    assert "max_completion_tokens" in last and "max_tokens" not in last and "temperature" not in last


def test_missing_usage_falls_back(monkeypatch):
    r = _resp("one two three")
    r.usage = None
    _install(monkeypatch, [r])
    out = client.call_llm("a b c d")
    assert (out["in_tokens"], out["out_tokens"]) == (4, 3)


def test_placeholder_model_rejected(monkeypatch):
    _install(monkeypatch, [_resp()])
    monkeypatch.setattr(client, "_cfg", {"model": "FILL_IN_MODEL_NAME"})
    with pytest.raises(RuntimeError):
        client.call_llm("p")


def test_throttle_spaces_requests_and_not_counted_in_time(monkeypatch):
    _install(monkeypatch, [_resp(), _resp()])
    monkeypatch.setattr(client, "_cfg", {"model": "m", "llm_min_interval_s": 5.0})
    slept = []
    clock = {"t": 100.0}
    monkeypatch.setattr(client.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(client.time, "sleep", lambda s: (slept.append(s), clock.__setitem__("t", clock["t"] + s)))
    monkeypatch.setattr(client, "_last_request_start", 0.0)
    client.call_llm("a")
    clock["t"] += 1.0          # only 1s passes before the next call
    out = client.call_llm("b")
    assert slept and abs(slept[-1] - 4.0) < 1e-6
    assert out["time_s"] < 1.0   # the wait is not part of measured latency
