"""AI backends for the shot storyboard and shot list. Pick one per project in brief.yaml:

    ai:
      provider: cursor   # cursor (Cursor pool) | grok (xAI API) | claude (Anthropic)
      model: grok-4.7    # optional; each provider has a default

Adding a backend: implement the ShotLLM protocol in llm/<name>.py, using that vendor's own SDK
and the shared prompts and schemas in llm/base.py, then register it below.
"""

from __future__ import annotations

from .base import LLMError, ShotDescription, ShotList, ShotLLM, ShotPick

PROVIDERS = ("claude", "cursor", "grok")


def get_provider(name: str, model: str | None = None, effort: str | None = None) -> ShotLLM:
    if name == "claude":
        from .claude import ClaudeProvider

        return ClaudeProvider(model, effort)
    if name == "cursor":
        from .cursor import CursorProvider

        return CursorProvider(model, effort)
    if name == "grok":
        from .grok import GrokProvider

        return GrokProvider(model, effort)
    raise LLMError(f"unknown AI provider {name!r}; choose one of {', '.join(PROVIDERS)}")


__all__ = ["PROVIDERS", "LLMError", "ShotDescription", "ShotLLM", "ShotList", "ShotPick", "get_provider"]
