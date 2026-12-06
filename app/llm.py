"""LLM provider factory.

Ollama is the default: it runs an open-source model on your own machine,
so no API key is needed and nothing leaves your computer.
"""

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings


def make_llm(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise ValueError("LLM_PROVIDER=openai needs OPENAI_API_KEY in your .env file.")
        return ChatOpenAI(
            model=settings.openai_model, temperature=0, api_key=settings.openai_api_key
        )

    from langchain_ollama import ChatOllama

    return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0)
