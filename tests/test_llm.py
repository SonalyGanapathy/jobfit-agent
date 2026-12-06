import pytest
from langchain_ollama import ChatOllama

from app.config import Settings
from app.llm import make_llm


def test_ollama_is_default_and_needs_no_key():
    llm = make_llm(Settings(_env_file=None))

    assert isinstance(llm, ChatOllama)
    assert llm.model == "qwen2.5:7b"


def test_openai_without_key_fails_clearly():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        make_llm(Settings(_env_file=None, llm_provider="openai", openai_api_key=""))
