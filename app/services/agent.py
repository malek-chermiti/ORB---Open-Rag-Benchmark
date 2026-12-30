import json
import logging
import threading
import uuid
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama

from app.config import settings
from app.services.tools import search_knowledge_base

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful AI assistant with access to a medical document knowledge base. "
    "For each user question, call search_knowledge_base at most once. "
    "After receiving its result, answer the user without calling any tools again. "
    "If no relevant passages are found, say so clearly instead of searching repeatedly. "
    "Be concise and accurate."
)

# Mémoire en RAM par session (équivalent simple de MemorySaver).
_sessions: dict[str, list[BaseMessage]] = {}
_sessions_lock = threading.Lock()


def clear_session(session_id: str) -> None:
    """Efface l'historique d'une session."""
    with _sessions_lock:
        _sessions.pop(session_id, None)


def _format_output(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content or "", ensure_ascii=False)


def _extract_tool_query(args: Any) -> str:
    if isinstance(args, dict):
        return str(args.get("query", "")).strip()
    return str(args or "").strip()


def run_agent(
    *,
    message: str,
    session_id: str = "default",
    request_id: str | None = None,
    temperature: float = 0.7,
) -> dict[str, str]:
    """Exécute l'agent Ollama local avec l'outil search_knowledge_base et mémoire de session."""
    req_id = request_id or str(uuid.uuid4())
    model_name = settings.ollama_model
    base_url = settings.ollama_base_url

    try:
        model = ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=temperature,
        )
        model_with_tools = model.bind_tools([search_knowledge_base])

        logger.info(
            "[%s] Agent invocation started (model=%s, session_id=%s)",
            req_id,
            model_name,
            session_id,
        )

        with _sessions_lock:
            history = list(_sessions.get(session_id, []))

        user_msg = HumanMessage(content=message)
        conversation: list[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            *history,
            user_msg,
        ]

        first_response: AIMessage = model_with_tools.invoke(conversation)

        if first_response.tool_calls:
            tool_messages: list[ToolMessage] = []
            search_executed = False

            for idx, tool_call in enumerate(first_response.tool_calls):
                call_id = str(tool_call.get("id") or f"call-{idx}")
                call_name = str(tool_call.get("name") or "search_knowledge_base")

                if not search_executed and call_name == "search_knowledge_base":
                    query = _extract_tool_query(tool_call.get("args"))
                    tool_output = search_knowledge_base.invoke({"query": query})
                    search_executed = True
                else:
                    tool_output = (
                        "search_knowledge_base can only be called once per question. "
                        "Answer using the result already returned."
                    )

                tool_messages.append(
                    ToolMessage(
                        content=str(tool_output),
                        tool_call_id=call_id,
                        name=call_name,
                    )
                )

            # Appel sans outils liés pour garantir un maximum d'un appel d'outil.
            final_response: AIMessage = model.invoke(
                [*conversation, first_response, *tool_messages]
            )
        else:
            final_response = first_response

        output = _format_output(final_response.content)

        with _sessions_lock:
            _sessions[session_id] = [
                *history,
                user_msg,
                AIMessage(content=output),
            ]

        logger.info("[%s] Agent invocation completed", req_id)
        return {"output": output}
    except Exception:
        logger.exception("[%s] Agent invocation failed", req_id)
        raise


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if len(sys.argv) < 2:
        raise SystemExit('Usage : python -m app.services.agent "Votre question"')

    question = " ".join(sys.argv[1:])
    print(run_agent(message=question)["output"])
