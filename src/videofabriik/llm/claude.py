"""Claude adapter (Anthropic SDK). Default for business projects.

Credentials: an `ant auth login` profile or ANTHROPIC_API_KEY; the zero-arg client finds either.
Claude Opus 5.6 needs 30-day data retention on the account.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

import pydantic

from .base import CAPTION_SYSTEM, SHOTLIST_SYSTEM, LLMError, ShotDescription, ShotList

# models that take server-side refusal fallbacks ("default" routes by refusal category)
_FALLBACK_MODELS = {"claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-6",
                    "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}


def has_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()


class ClaudeProvider:
    name = "claude"
    default_model = "claude-opus-5-6"

    def __init__(self, model: str | None = None, effort: str | None = None):
        import anthropic

        if not has_credentials():
            raise LLMError("no Claude credentials: run `ant auth login`, or set ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic()
        self.model = model or self.default_model
        self.effort = effort

    def _parse(self, system: str, content: list[dict], schema: type, effort: str):
        import anthropic

        extra = {}
        if self.model in _FALLBACK_MODELS:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        last_error: Exception | None = None
        for _attempt in range(2):  # a schema-enforcement miss can succeed on a resend
            try:
                resp = self.client.beta.messages.parse(
                    model=self.model,
                    max_tokens=16000,
                    thinking={"type": "adaptive"},
                    output_config={"effort": self.effort or effort},
                    system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": content}],
                    output_format=schema,
                    **extra,
                )
            except (pydantic.ValidationError, ValueError) as exc:
                last_error = exc
                continue
            except anthropic.APIStatusError as exc:
                raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
            if resp.stop_reason == "end_turn" and resp.parsed_output is not None:
                return resp.parsed_output
            if resp.stop_reason == "refusal":
                category = resp.stop_details.category if resp.stop_details else None
                raise LLMError(f"Claude declined ({category})")
            last_error = LLMError(f"no usable output: stop_reason={resp.stop_reason}")
        raise LLMError(str(last_error))

    def describe_shot(self, frames: list[tuple[float, bytes]], context: str) -> ShotDescription:
        content: list[dict] = []
        for t, jpeg in frames:
            content.append({"type": "text", "text": f"Frame at {t:.1f}s:"})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(jpeg).decode()}})
        content.append({"type": "text", "text": context})
        return self._parse(CAPTION_SYSTEM, content, ShotDescription, effort="low")

    def pick_shots(self, request: str) -> ShotList:
        return self._parse(SHOTLIST_SYSTEM, [{"type": "text", "text": request}], ShotList, effort="high")

    def structured(self, system: str, text: str, schema: type, images: list[bytes] | None = None,
                   effort: str = "medium"):
        """Any prompt -> a validated Pydantic object. images: JPEG bytes, shown before the text."""
        content: list[dict] = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                             "data": base64.standard_b64encode(j).decode()}}
                               for j in images or []]
        content.append({"type": "text", "text": text})
        return self._parse(system, content, schema, effort=effort)
