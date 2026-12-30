from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from app.services import agent, tools


def test_search_knowledge_base_formats_results_and_empty() -> None:
    sample_matches = [
        {
            "id": "doc-1-chunk-0",
            "score": 0.9123,
            "text": "La tension artérielle normale est autour de 120/80 mmHg.",
            "source": "guide.pdf",
            "page": 2,
            "chunk_index": 0,
        }
    ]
    with patch.object(tools, "query_knowledge_base", return_value=sample_matches):
        out = tools.search_knowledge_base.invoke({"query": "tension normale"})
    assert "guide.pdf" in out
    assert "page 2" in out
    assert "120/80 mmHg" in out

    with patch.object(tools, "query_knowledge_base", return_value=[]):
        empty_out = tools.search_knowledge_base.invoke({"query": "sujet absent"})
    assert "No relevant passages found" in empty_out


def test_run_agent_calls_tool_at_most_once_and_keeps_memory() -> None:
    agent.clear_session("test-session")

    mock_model = MagicMock()
    mock_bound = MagicMock()
    mock_model.bind_tools.return_value = mock_bound

    # Premier tour : le modèle tente 2 appels d'outil ; seul le 1er doit s'exécuter.
    first_ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "search_knowledge_base", "args": {"query": "diabète"}},
            {"id": "c2", "name": "search_knowledge_base", "args": {"query": "doublon"}},
        ],
    )
    second_ai = AIMessage(content="Le diabète est une hyperglycémie chronique.")
    mock_bound.invoke.side_effect = [first_ai, AIMessage(content="Avec plaisir.")]
    mock_model.invoke.return_value = second_ai

    mock_tool = MagicMock()
    mock_tool.invoke.return_value = "[1] Source: diabete.pdf (page 1, score 0.880)\nHyperglycémie chronique."

    with (
        patch.object(agent, "ChatOllama", return_value=mock_model) as mock_chat_cls,
        patch.object(agent, "search_knowledge_base", mock_tool),
    ):
        res1 = agent.run_agent(
            session_id="test-session",
            message="Qu'est-ce que le diabète ?",
            request_id="req-1",
        )
        res2 = agent.run_agent(
            session_id="test-session",
            message="Merci !",
            request_id="req-2",
        )

    assert res1 == {"output": "Le diabète est une hyperglycémie chronique."}
    assert res2 == {"output": "Avec plaisir."}
    assert mock_tool.invoke.call_count == 1
    assert mock_chat_cls.call_args.kwargs["model"] == agent.settings.ollama_model
    # Au second tour, l'historique contient le 1er message utilisateur et la 1re réponse.
    second_call_messages = mock_bound.invoke.call_args_list[1].args[0]
    assert len(second_call_messages) == 4  # System + Human1 + AI1 + Human2
    agent.clear_session("test-session")
