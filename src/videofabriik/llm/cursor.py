"""Cursor adapter (Grok Build SDK, `cursor-sdk`). Default for personal projects on the Cursor pool.

Credentials: CURSOR_API_KEY, a Cursor user API key. Calls bill the included Cursor pool, the same
as the IDE and Hermes. Images go in on the user message; structured output uses
SendOptions.output_schema with the same Pydantic schemas as the other adapters.

The local agent runs with no built-in tools. Custom system prompts are not enabled on every
Cursor account, so the task instructions go in the user message ahead of the request.
"""

from __future__ import annotations

import json
import os
import tempfile

from .base import CAPTION_SYSTEM, SHOTLIST_SYSTEM, LLMError, ShotDescription, ShotList


def has_credentials() -> bool:
    return bool(os.environ.get("CURSOR_API_KEY"))


def _json_schema(schema: type) -> dict:
    js = schema.model_json_schema()
    js.setdefault("type", "object")
    return js


class CursorProvider:
    name = "cursor"
    default_model = "grok-4.7"

    def __init__(self, model: str | None = None, effort: str | None = None):
        if not has_credentials():
            raise LLMError("no Cursor credentials: set CURSOR_API_KEY "
                           "(a Cursor user API key from the dashboard; bills the included Cursor pool)")
        self.api_key = os.environ["CURSOR_API_KEY"]
        self.model = model or self.default_model
        self.effort = effort

    def _parse(self, system_text: str, text: str, schema: type, images: list[bytes] | None = None):
        from cursor_sdk import (
            Agent,
            AgentOptions,
            CursorAgentError,
            LocalAgentOptions,
            SDKImage,
            SendOptions,
            UserMessage,
        )

        prompt = f"{system_text.strip()}\n\n{text}"
        message: str | UserMessage
        if images:
            message = UserMessage(
                text=prompt,
                images=[SDKImage.from_data(jpeg, "image/jpeg") for jpeg in images],
            )
        else:
            message = prompt
        last_error: Exception | None = None
        for _attempt in range(2):
            try:
                # an empty scratch folder per call: the agent has no tools, but it still wants a cwd
                with tempfile.TemporaryDirectory(prefix="vf-cursor-") as cwd, Agent.create(
                    AgentOptions(
                        api_key=self.api_key,
                        model=self.model,
                        local=LocalAgentOptions(cwd=cwd),
                        tools=[],
                    )
                ) as agent:
                    result = agent.send(message, SendOptions(output_schema=_json_schema(schema))).wait()
            except CursorAgentError as exc:
                last_error = exc
                continue
            except Exception as exc:  # noqa: BLE001  (bridge and validation errors share no base class)
                last_error = exc
                continue
            if result.status != "finished":
                last_error = LLMError(
                    f"Cursor run {result.status}"
                    + (f" ({result.error_code})" if result.error_code else "")
                    + (f": {result.error_message}" if result.error_message else "")
                )
                continue
            payload = result.structured_output
            if payload is None and result.result:
                try:
                    payload = json.loads(result.result)
                except json.JSONDecodeError as exc:
                    last_error = exc
                    continue
            try:
                return schema.model_validate(payload)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        raise LLMError(f"Cursor call failed: {last_error}")

    def describe_shot(self, frames: list[tuple[float, bytes]], context: str) -> ShotDescription:
        labels = "\n".join(f"Image {i} is the frame at {t:.1f}s." for i, (t, _) in enumerate(frames, 1))
        images = [jpeg for _, jpeg in frames]
        return self._parse(CAPTION_SYSTEM, f"{labels}\n\n{context}", ShotDescription, images)

    def pick_shots(self, request: str) -> ShotList:
        return self._parse(SHOTLIST_SYSTEM, request, ShotList)

    def structured(self, system_text: str, text: str, schema: type, images: list[bytes] | None = None,
                   effort: str = "medium"):
        return self._parse(system_text, text, schema, images)
