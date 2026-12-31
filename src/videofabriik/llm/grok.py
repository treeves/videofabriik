"""Grok adapter (xAI's official SDK, `xai-sdk`). Default for personal projects.

Credentials: XAI_API_KEY. Images go in as base64 data URLs; structured output uses chat.parse()
with the same Pydantic schemas as the Claude adapter.
"""

from __future__ import annotations

import base64
import os

from .base import CAPTION_SYSTEM, SHOTLIST_SYSTEM, LLMError, ShotDescription, ShotList


def has_credentials() -> bool:
    return bool(os.environ.get("XAI_API_KEY"))


class GrokProvider:
    name = "grok"
    default_model = "grok-4.7"

    def __init__(self, model: str | None = None, effort: str | None = None):
        from xai_sdk import Client

        if not has_credentials():
            raise LLMError("no Grok credentials: set XAI_API_KEY (create one at console.x.ai)")
        self.client = Client()
        self.model = model or self.default_model
        self.effort = effort if effort in ("low", "high") else None  # what reasoning_effort accepts

    def _parse(self, system_text: str, parts: list, schema: type):
        from xai_sdk.chat import system, user

        kwargs = {"reasoning_effort": self.effort} if self.effort else {}
        last_error: Exception | None = None
        for _attempt in range(2):
            try:
                chat = self.client.chat.create(
                    model=self.model, messages=[system(system_text)], max_tokens=16000, **kwargs
                )
                chat.append(user(*parts))
                _response, parsed = chat.parse(schema)
                return parsed
            except Exception as exc:  # noqa: BLE001  (gRPC and validation errors share no base class)
                last_error = exc
        raise LLMError(f"Grok call failed: {last_error}")

    def describe_shot(self, frames: list[tuple[float, bytes]], context: str) -> ShotDescription:
        from xai_sdk.chat import image

        parts: list = []
        for t, jpeg in frames:
            parts.append(f"Frame at {t:.1f}s:")
            parts.append(image(f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}", detail="high"))
        parts.append(context)
        return self._parse(CAPTION_SYSTEM, parts, ShotDescription)

    def pick_shots(self, request: str) -> ShotList:
        return self._parse(SHOTLIST_SYSTEM, [request], ShotList)

    def structured(self, system_text: str, text: str, schema: type, images: list[bytes] | None = None,
                   effort: str = "medium"):
        from xai_sdk.chat import image

        parts: list = [image(f"data:image/jpeg;base64,{base64.b64encode(j).decode()}", detail="high")
                       for j in images or []]
        parts.append(text)
        return self._parse(system_text, parts, schema)
