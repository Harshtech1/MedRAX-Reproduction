"""Build the controller LLM that drives the MedRAX agent.

The paper uses GPT-4o. This reproduction also supports Gemini as a documented controller
substitution. The provider must be named explicitly and a missing credential is an error:
there is no silent fallback from one provider to the other.
"""

import os
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

PROVIDERS = ("openai", "gemini")


class ControllerConfigError(ValueError):
    """Raised when the controller LLM is misconfigured."""


def build_controller_llm(
    provider: str,
    model: str,
    temperature: float,
    top_p: float,
    *,
    vertexai: bool | None = None,
    max_retries: int = 6,
    timeout: float | None = 120.0,
) -> BaseChatModel:
    """Return a LangChain chat model for ``provider``.

    Args:
        provider: ``"openai"`` (paper setting) or ``"gemini"``.
        model: Model name, e.g. ``"gpt-4o"`` or ``"gemini-3.5-flash-lite"``.
        temperature, top_p: Sampling settings (paper: 0.2 and 0.95).
        vertexai: Gemini only. ``True`` for Vertex AI (including express-mode API keys),
            ``False`` for the Gemini Developer API (AI Studio keys), ``None`` to read
            ``GOOGLE_GENAI_USE_VERTEXAI``.
        max_retries: Retries on transient errors such as rate limits (429).
        timeout: Per-request timeout in seconds.
    """
    provider = (provider or "").strip().lower()
    if provider not in PROVIDERS:
        raise ControllerConfigError(
            f"Controller provider must be one of {PROVIDERS}, got {provider!r}."
        )
    if not model:
        raise ControllerConfigError("Controller model name must be set.")

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {}
        if api_key := os.getenv("OPENAI_API_KEY"):
            kwargs["api_key"] = api_key
        else:
            raise ControllerConfigError("Provider 'openai' selected but OPENAI_API_KEY is not set.")
        if base_url := os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = base_url
        return ChatOpenAI(
            model=model, temperature=temperature, top_p=top_p,
            max_retries=max_retries, timeout=timeout, **kwargs,
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ControllerConfigError(
            "Provider 'gemini' selected but neither GEMINI_API_KEY nor GOOGLE_API_KEY is set."
        )
    if vertexai is None:
        env = os.getenv("GOOGLE_GENAI_USE_VERTEXAI")
        vertexai = env.strip().lower() in ("1", "true", "yes") if env else None
    if vertexai is None:
        raise ControllerConfigError(
            "Provider 'gemini': set medrax.vertexai (true for Vertex AI / express-mode keys, "
            "false for AI Studio keys) or GOOGLE_GENAI_USE_VERTEXAI."
        )
    return ChatGoogleGenerativeAI(
        model=model, temperature=temperature, top_p=top_p, api_key=api_key,
        vertexai=vertexai, max_retries=max_retries, timeout=timeout,
    )


def message_text(message: Any) -> str:
    """Plain text of a LangChain message, whatever the provider's content format.

    OpenAI returns ``content`` as a string. Gemini returns a list of content blocks (text plus
    thought-signature blocks). Code that parses answers must use this helper, not ``.content``.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return "" if content is None else str(content)
