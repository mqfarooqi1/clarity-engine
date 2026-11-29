"""llm_denoise.py against the real Anthropic SDK, with the network replaced."""

from __future__ import annotations

import json
from pathlib import Path

import anthropic
import httpx2
import pytest

import llm_denoise as ld


def message(content: list[dict], stop_reason: str = "end_turn") -> dict:
    return {"id": "msg_test", "type": "message", "role": "assistant",
            "model": "claude-opus-5-5", "content": content, "stop_reason": stop_reason,
            "stop_sequence": None, "usage": {"input_tokens": 50, "output_tokens": 20}}


def decision(label: str, confidence: float) -> dict:
    body = {"label": label, "confidence": confidence, "reasoning": "test"}
    return message([{"type": "text", "text": json.dumps(body)}])


class Scripted:
    def __init__(self, *responses: dict) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(200, json=self.responses.pop(0))

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i].content)

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(
            api_key="sk-test", max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self._handle)))


def test_the_request() -> None:
    s = Scripted(decision("billing", 0.9))
    d = ld.adjudicate("charged again after I left",
                      [("you overcharged me again", "billing")], client=s.client())
    assert d.label == "billing"
    body = s.body()
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 16000  # room for thinking and the label
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert isinstance(body["system"], str)  # no cache breakpoint on a short prompt
    assert '[billing] "you overcharged me again"' in body["messages"][0]["content"]


def test_the_batch_accepts_confident_labels_and_routes_the_rest() -> None:
    s = Scripted(decision("billing", 0.9), decision("uncertain", 0.3),
                 decision("shipping", 0.5))
    out = ld.adjudicate_batch(ld.RESIDUAL, client=s.client())
    assert [r["accept"] for r in out] == [True, False, False]


@pytest.mark.parametrize("stop_reason,message_part", [
    ("refusal", "declined"),
    ("max_tokens", "ran out of output tokens"),
])
def test_no_label_raises_instead_of_returning_none(stop_reason: str, message_part: str) -> None:
    s = Scripted(message([], stop_reason))
    with pytest.raises(ld.DenoiseError, match=message_part):
        ld.adjudicate("ok", client=s.client())


def test_the_demo_without_credentials_prints_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
                 "ANTHROPIC_FEDERATION_RULE_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    ld._demo()
    out = capsys.readouterr().out
    assert "No Anthropic credentials found" in out
    assert "charged again after I left" in out
