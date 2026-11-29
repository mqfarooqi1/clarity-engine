"""
Relabel the ambiguous residual with an LLM.

The k-NN voting in clarity_engine.py handles the dense, easy cases. What's left
is the genuinely ambiguous rows — short, contradictory, or boundary cases where
the neighbourhood vote is low-confidence. The point of using an LLM here is to
spend it only on that residual, not on the whole dataset.

For each message it sends Claude the row, the label taxonomy with definitions,
and the row's noisy neighbours as context, and asks for a label. A few details
that make it usable:

  * Structured output — the label is constrained to the known classes or
    "uncertain", so you always get a valid value and never parse free text.
  * Adaptive thinking — lets the model spend more reasoning on hard rows. The
    token limit is 16000 because thinking counts against it: an earlier limit
    of 2000 could be used up by reasoning before the label was written.
  * Neighbour context — grounds the decision in your data, not the model's priors.
  * Abstention — low-confidence rows return "uncertain" and route to a human.
  * Failure is loud — a refusal or a cut-off answer raises DenoiseError rather
    than quietly returning no label.

No prompt caching: the taxonomy and instructions are a few hundred tokens,
below the minimum the API will cache, so a cache breakpoint would do nothing.
With a much longer prompt (many labelled examples, say) it would pay off.

For large jobs you'd run this through the Batches API (about half the price,
asynchronous) rather than a loop.

    pip install -r requirements.txt
    set ANTHROPIC_API_KEY=...        (PowerShell:  $env:ANTHROPIC_API_KEY="...")
    python llm_denoise.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5",
                    "claude-opus-5", "claude-sonnet-5-5"}

# The label taxonomy WITH definitions. Giving the model crisp definitions is
# what turns a guess into a grounded decision.
INTENTS = {
    "billing": "Charges, refunds, invoices, payments, overcharges, fees.",
    "technical": "Bugs, crashes, errors, things not loading or not working.",
    "shipping": "Deliveries, packages, tracking, late or wrong orders.",
    "cancellation": "Cancelling a subscription, closing/deleting an account, unsubscribing.",
    "praise": "Compliments, thanks, positive feedback.",
}

# A Literal type makes the label provably one of the classes (or "uncertain").
# Pydantic turns this into a JSON-schema enum the API enforces.
IntentLabel = Literal[
    "billing", "technical", "shipping", "cancellation", "praise", "uncertain"
]


class LabelDecision(BaseModel):
    """The structured verdict the model must return for one message."""
    label: IntentLabel = Field(
        description="The single best intent, or 'uncertain' if genuinely unclear."
    )
    confidence: float = Field(
        description="Calibrated confidence from 0.0 to 1.0 in the chosen label."
    )
    reasoning: str = Field(
        description="One or two sentences justifying the label."
    )


class DenoiseError(RuntimeError):
    """The model declined, or stopped before giving a label."""


def system_prompt() -> str:
    taxonomy = "\n".join(f"  - {name}: {desc}" for name, desc in INTENTS.items())
    return (
        "You are an expert data-labeller cleaning a noisy customer-support "
        "dataset. Classify each message into exactly one intent. The intents "
        "and their definitions are:\n\n"
        f"{taxonomy}\n\n"
        "Rules:\n"
        "  - Judge by MEANING, not keywords. Messages are short, messy, and "
        "may have typos.\n"
        "  - You will be shown the message's nearest semantic neighbours and "
        "their (possibly noisy) labels as context. Weigh them, but trust the "
        "message's own meaning over a single neighbour.\n"
        "  - If the message is genuinely too vague to classify confidently, "
        "return 'uncertain' rather than guessing. An honest 'uncertain' is "
        "better than a confident wrong label.\n"
        "  - Always return calibrated confidence: high only when you are sure."
    )


def _user_text(message: str, neighbours: list[tuple[str, str]] | None) -> str:
    parts = [f'MESSAGE TO LABEL:\n"{message}"']
    if neighbours:
        ctx = "\n".join(f'  - [{lab}] "{txt}"' for txt, lab in neighbours)
        parts.append(f"\nNEAREST SEMANTIC NEIGHBOURS (text + noisy label):\n{ctx}")
    parts.append("\nReturn the intent, your confidence, and brief reasoning.")
    return "\n".join(parts)


def have_credentials() -> bool:
    """Whether the Anthropic SDK will find a credential, including the profile
    that `ant auth login` stores, which needs no environment variable."""
    if any(os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                                       "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID")):
        return True
    if os.environ.get("ANTHROPIC_CONFIG_DIR"):
        base = Path(os.environ["ANTHROPIC_CONFIG_DIR"])
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Anthropic"
    else:
        base = Path.home() / ".config" / "anthropic"
    creds = base / "credentials"
    return creds.is_dir() and any(creds.glob("*.json"))


def adjudicate(
    message: str,
    neighbours: list[tuple[str, str]] | None = None,
    client: Any = None,
    model: str = MODEL,
) -> LabelDecision:
    """Ask Claude to label one ambiguous message, grounded in its neighbours.

    `neighbours` is a list of (text, noisy_label) tuples from the semantic
    consensus step. Returns a validated LabelDecision (label may be 'uncertain').
    """
    import anthropic

    client = client or anthropic.Anthropic()
    extra: dict[str, Any] = {}
    if model in _FALLBACK_MODELS:
        extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    response = client.beta.messages.parse(
        model=model,
        max_tokens=MAX_TOKENS,
        thinking={"type": "adaptive"},
        output_config={"effort": EFFORT},
        system=system_prompt(),
        messages=[{"role": "user", "content": _user_text(message, neighbours)}],
        output_format=LabelDecision,  # guaranteed schema-valid result
        **extra,
    )
    if response.stop_reason == "refusal":
        raise DenoiseError("the model declined to label this message")
    if response.stop_reason == "max_tokens":
        raise DenoiseError("the model ran out of output tokens before giving a label")
    if response.parsed_output is None:
        raise DenoiseError("the response contained no label")
    return response.parsed_output


def adjudicate_batch(
    items: list[dict],
    confidence_gate: float = 0.6,
    client: Any = None,
    model: str = MODEL,
) -> list[dict]:
    """Adjudicate many messages. Each item: {"text": str, "neighbours": [...]}.

    Returns the input enriched with 'label', 'confidence', 'reasoning', and an
    'accept' flag (False => abstained, route to a human). For very large jobs,
    swap this loop for the Batches API (50% cheaper, async) — see ADVANCED.md §6.
    """
    import anthropic

    client = client or anthropic.Anthropic()
    out = []
    for it in items:
        d = adjudicate(it["text"], it.get("neighbours"), client=client, model=model)
        out.append({
            **it,
            "label": d.label,
            "confidence": d.confidence,
            "reasoning": d.reasoning,
            "accept": d.label != "uncertain" and d.confidence >= confidence_gate,
        })
    return out


# A few genuinely ambiguous messages the cheap tiers would flag as low-confidence,
# each paired with the noisy neighbours semantic consensus found nearby.
RESIDUAL = [
    {"text": "charged again after I left",
     "neighbours": [("stop charging me I am leaving", "cancellation"),
                    ("you overcharged me again", "billing"),
                    ("I want to cancel my subscription", "cancellation")]},
    {"text": "still not working",
     "neighbours": [("the app keeps crashing", "technical"),
                    ("where is my package", "shipping"),
                    ("it says server error every time", "technical")]},
    {"text": "thanks but the box was empty",
     "neighbours": [("thank you so much this is great", "praise"),
                    ("I got the wrong item in my box", "shipping"),
                    ("my order has not arrived yet", "shipping")]},
]


# --------------------------------------------------------------------------
def _demo() -> None:
    if not have_credentials():
        print("No Anthropic credentials found (ANTHROPIC_API_KEY, or `ant auth login`).")
        print("Showing the plan only.\n")
        print(f"This module would send these vague messages to {MODEL},")
        print("each with its semantic neighbours as context, and return a")
        print("schema-validated {label, confidence, reasoning} — abstaining when unsure:\n")
        for it in RESIDUAL:
            print(f'   "{it["text"]}"')
        return

    print(f"Adjudicating {len(RESIDUAL)} ambiguous messages with {MODEL}...\n")
    results = adjudicate_batch(RESIDUAL)
    for r in results:
        flag = "ACCEPT" if r["accept"] else "ABSTAIN -> human"
        print(f'"{r["text"]}"')
        print(f'   -> {r["label"]}  (conf {r["confidence"]:.2f})  [{flag}]')
        print(f'      {r["reasoning"]}\n')


if __name__ == "__main__":
    _demo()
