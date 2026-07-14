"""LLM client for rule_agent.

When invoked from the backend, the active configuration is supplied via
``sap.services.llm.runtime_config`` as an ``LLMRuntimeConfig`` object and the client
is built directly from those database values.

Standalone runs still fall back to ``.env`` variables.
"""

import os

from dotenv import load_dotenv

load_dotenv()

_AGENT_NAME = "rule_agent"
_DEFAULT_TEMPERATURE = 0.2
_env_llm = None


def _maybe_wrap_llm(base_llm, agent_name):
    try:
        from sap.services.llm.extract_token_usage import wrap_llm
        from sap.services.llm.runtime_config import get_invocation_user

        return wrap_llm(
            base_llm,
            user=get_invocation_user(),
            agent_name=agent_name,
        )
    except ImportError:
        return base_llm


def _build_llm():
    try:
        from sap.services.llm.client_factory import (
            build_llm_from_config,
            build_llm_from_env,
        )
        from sap.services.llm.runtime_config import get_runtime_config

        runtime_config = get_runtime_config()
        if runtime_config is not None:
            explicit_temp = os.getenv("LLM_TEMPERATURE")
            return build_llm_from_config(
                runtime_config,
                default_temperature=_DEFAULT_TEMPERATURE,
                explicit_temperature=float(explicit_temp) if explicit_temp else None,
            )
        return build_llm_from_env(default_temperature=_DEFAULT_TEMPERATURE)
    except ImportError:
        return _build_llm_from_env_only()


def _build_llm_from_env_only():
    raw = (os.getenv("LLM_PROVIDER") or "gpt").strip().lower()
    provider = "claude" if raw in {"claude", "anthropic"} else "gpt"
    explicit_temp = os.getenv("LLM_TEMPERATURE")
    temperature = float(explicit_temp) if explicit_temp else _DEFAULT_TEMPERATURE

    if provider == "claude":
        from langchain_anthropic import ChatAnthropic

        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "LLM_PROVIDER=claude but ANTHROPIC_API_KEY is not set in .env"
            )

        kwargs = {"model": os.getenv("CLAUDE_MODEL", "claude-opus-4-7")}
        if explicit_temp is not None:
            kwargs["temperature"] = temperature
        return ChatAnthropic(**kwargs)

    from langchain_openai import ChatOpenAI

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("LLM_PROVIDER=gpt but OPENAI_API_KEY is not set in .env")

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-5.4"),
        temperature=temperature,
    )


def get_llm():
    runtime_config = None
    try:
        from sap.services.llm.runtime_config import get_runtime_config

        runtime_config = get_runtime_config()
    except ImportError:
        pass

    if runtime_config is not None:
        return _maybe_wrap_llm(_build_llm(), _AGENT_NAME)

    global _env_llm
    if _env_llm is None:
        _env_llm = _maybe_wrap_llm(_build_llm(), _AGENT_NAME)
    return _env_llm


class _LazyLLMProxy:
    def invoke(self, *args, **kwargs):
        return get_llm().invoke(*args, **kwargs)

    def with_structured_output(self, *args, **kwargs):
        return get_llm().with_structured_output(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(get_llm(), name)


llm = _LazyLLMProxy()
