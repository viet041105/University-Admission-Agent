# src/llm/llm_chain.py
# Khoi tao LLM qua OpenRouter + LangChain

import logging
from typing import Dict, Generator, List, Optional

from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LOG_FORMAT,
    LOG_LEVEL,
)
from src.llm.prompt_templates import SYSTEM_PROMPT

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

_llm = None


def get_llm():
    """Tao va cache LLM instance (singleton)."""
    global _llm
    if _llm is None:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError("Thieu langchain-openai: pip install langchain-openai")

        _llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            openai_api_key=OPENROUTER_API_KEY,
            openai_api_base=OPENROUTER_BASE_URL,
            default_headers={
                "HTTP-Referer": "https://rag-tuyensinh.local",
                "X-Title": "RAG Tuyen Sinh Chatbot",
            },
        )
        logger.info(f"LLM da khoi tao: {LLM_MODEL}")
    return _llm


def build_messages(user_prompt: str, chat_history: Optional[List[Dict[str, str]]] = None) -> List:
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    if chat_history:
        history_to_include = chat_history[:-1] if chat_history else []
        for turn in history_to_include:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            elif turn["role"] == "assistant":
                messages.append(AIMessage(content=turn["content"]))
    messages.append(HumanMessage(content=user_prompt))
    return messages


def call_llm(user_prompt: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
    """Goi LLM va tra ve phan tra loi day du."""
    llm = get_llm()
    messages = build_messages(user_prompt, chat_history)
    logger.info(f"Dang goi LLM ({LLM_MODEL})...")

    try:
        response = llm.invoke(messages)
        answer = response.content
        logger.info(f"LLM tra loi: {len(answer)} ky tu")
        return answer
    except Exception as e:
        logger.error(f"Loi khi goi LLM: {e}")
        raise RuntimeError(f"Khong the ket noi den LLM. Chi tiet: {e}")


def call_llm_streaming(user_prompt: str, chat_history: Optional[List[Dict[str, str]]] = None) -> Generator[str, None, None]:
    """Goi LLM voi che do streaming."""
    llm = get_llm()
    messages = build_messages(user_prompt, chat_history)
    logger.info(f"Dang streaming LLM ({LLM_MODEL})...")

    try:
        for chunk in llm.stream(messages):
            if chunk.content:
                yield chunk.content
    except Exception as e:
        logger.error(f"Loi khi streaming LLM: {e}")
        yield f"\n[LOI KET NOI: {e}]"


def check_llm_connection() -> bool:
    try:
        response = call_llm("Tra loi voi dung 2 tu: 'San sang'")
        return len(response.strip()) > 0
    except Exception:
        return False
