from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from backend.agent import graph as agent_graph
from backend.agent.sql_safety import validate_select


SCHEMA = {
    "tables": {
        "predictions": [
            {"name": "id", "type": "int", "nullable": False},
            {"name": "severity_score", "type": "float", "nullable": True},
        ]
    },
    "relationships": [],
}


@pytest.mark.parametrize("query", [
    "DELETE FROM predictions",
    "SELECT id FROM predictions; DELETE FROM predictions",
    "SELECT id FROM secret_table LIMIT 5",
    "SELECT id FROM predictions FOR UPDATE",
    "SELECT image_base64 FROM predictions",
])
def test_validator_rejects_unsafe_or_unapproved_queries(query):
    with pytest.raises(ValueError):
        validate_select(query, {"predictions"})


def test_validator_caps_limit_and_adds_default_limit():
    assert validate_select("SELECT id FROM predictions LIMIT 5000", {"predictions"}).endswith("LIMIT 100")
    assert validate_select("SELECT id FROM predictions", {"predictions"}).endswith("LIMIT 100")


def test_schema_retrieval_is_dynamic_and_hides_image_payload(monkeypatch):
    class FakeCursor:
        description = None

        def __init__(self):
            self.calls = 0

        def execute(self, query, params):
            self.calls += 1

        def fetchall(self):
            if self.calls == 1:
                return [
                    {"TABLE_NAME": "predictions", "COLUMN_NAME": "id", "COLUMN_TYPE": "int", "IS_NULLABLE": "NO"},
                    {"TABLE_NAME": "predictions", "COLUMN_NAME": "image_base64", "COLUMN_TYPE": "longtext", "IS_NULLABLE": "YES"},
                ]
            return [{
                "TABLE_NAME": "predictions", "COLUMN_NAME": "owner_id",
                "REFERENCED_TABLE_NAME": "owners", "REFERENCED_COLUMN_NAME": "id",
            }]

        def close(self):
            pass

    class FakeConnection:
        def cursor(self, dictionary=True):
            return FakeCursor()

        def close(self):
            pass

    monkeypatch.setattr("backend.agent.database.connect_readonly", FakeConnection)
    from backend.agent.database import inspect_schema

    schema = inspect_schema()
    assert [column["name"] for column in schema["tables"]["predictions"]] == ["id"]
    assert schema["relationships"][0]["references_table"] == "owners"


def test_graph_generates_executes_and_returns_rows(monkeypatch):
    monkeypatch.setattr(agent_graph, "inspect_schema", lambda: SCHEMA)
    monkeypatch.setattr(agent_graph, "execute_read_query", lambda query: (["id"], [{"id": 3}]))
    model = Mock()
    model.invoke.side_effect = [AIMessage(content="SELECT id FROM predictions LIMIT 10"), AIMessage(content="One matching scan.")]
    monkeypatch.setattr(agent_graph, "_model", lambda: model)
    graph = agent_graph.build_sql_agent()

    result = graph.invoke(
        {"user_question": "Show a scan", "conversation_history": [], "retry_count": 0},
        config={"configurable": {"thread_id": "rows-session"}},
    )
    assert result["final_response"] == "One matching scan."
    assert result["query_results"] == [{"id": 3}]
    assert result["result_columns"] == ["id"]


def test_severity_threshold_question_runs_without_model_call(monkeypatch):
    monkeypatch.setattr(agent_graph, "inspect_schema", lambda: SCHEMA)
    monkeypatch.setattr(
        agent_graph,
        "execute_read_query",
        lambda query: (
            ["wound_count", "severity_threshold_percent"],
            [{"wound_count": 4, "severity_threshold_percent": 50.0}],
        ),
    )
    model = Mock()
    monkeypatch.setattr(agent_graph, "_model", lambda: model)
    result = agent_graph.build_sql_agent().invoke(
        {
            "user_question": "How many wounds have below 50% severity?",
            "conversation_history": [],
            "retry_count": 0,
        },
        config={"configurable": {"thread_id": "severity-session"}},
    )
    assert result["final_response"] == "4 wounds have a severity score below 50%."
    assert result["query_results"][0]["wound_count"] == 4
    model.assert_not_called()


def test_final_response_summarizes_results_without_repeating_table(monkeypatch):
    model = Mock()
    model.invoke.return_value = AIMessage(content=(
        "The 2 predictions both have Moderate severity, with scores ranging from 0.40 to 0.56.\n\n"
        "| id | filename |\n|---|---|\n| 1 | 213.jpg |"
    ))
    monkeypatch.setattr(agent_graph, "_model", lambda: model)
    state = {
        "user_question": "Explain these moderate predictions",
        "requires_database": True,
        "result_columns": ["id", "filename", "severity_grade", "severity_score"],
        "query_results": [
            {"id": 1, "filename": "213.jpg", "severity_grade": "Moderate", "severity_score": 0.4},
            {"id": 2, "filename": "495.jpg", "severity_grade": "Moderate", "severity_score": 0.56},
        ],
        "conversation_history": [],
    }
    result = agent_graph.generate_final_response(state)
    prompt_data = model.invoke.call_args.args[0][1].content
    assert "average" in prompt_data
    assert "213.jpg" not in prompt_data
    assert "| id | filename |" not in result["final_response"]
    assert "both have Moderate severity" in result["final_response"]


def test_graph_retries_execution_error_and_corrects_sql(monkeypatch):
    monkeypatch.setattr(agent_graph, "inspect_schema", lambda: SCHEMA)
    execute = Mock(side_effect=[RuntimeError("unknown column"), (["id"], [{"id": 1}])])
    monkeypatch.setattr(agent_graph, "execute_read_query", execute)
    model = Mock()
    model.invoke.side_effect = [
        AIMessage(content="SELECT missing FROM predictions LIMIT 10"),
        AIMessage(content="SELECT id FROM predictions LIMIT 10"),
        AIMessage(content="Found one row."),
    ]
    monkeypatch.setattr(agent_graph, "_model", lambda: model)
    result = agent_graph.build_sql_agent().invoke(
        {"user_question": "Show the scan", "conversation_history": [], "retry_count": 0},
        config={"configurable": {"thread_id": "retry-session"}},
    )
    assert execute.call_count == 2
    assert result["final_response"] == "Found one row."


def test_checkpoint_threads_keep_conversation_histories_separate():
    graph = agent_graph.build_sql_agent()
    for thread_id, question in [("first-session", "hello"), ("second-session", "thanks")]:
        graph.invoke(
            {"user_question": question, "conversation_history": [], "retry_count": 0},
            config={"configurable": {"thread_id": thread_id}},
        )

    first = graph.get_state({"configurable": {"thread_id": "first-session"}}).values
    second = graph.get_state({"configurable": {"thread_id": "second-session"}}).values
    assert first["conversation_history"][0]["content"] == "hello"
    assert second["conversation_history"][0]["content"] == "thanks"
    assert first["conversation_history"] != second["conversation_history"]


def test_fastapi_handler_keeps_existing_response_shape(monkeypatch):
    from backend import main

    class FakeGraph:
        def get_state(self, config):
            return Mock(values={})

        def invoke(self, state, config):
            return {
                "final_response": "One wound.",
                "result_columns": ["wound_count"],
                "query_results": [{"wound_count": 1}],
            }

    monkeypatch.setattr(main, "sql_agent", FakeGraph())
    response = main.sql_chat(main.SQLChatRequest(
        messages=[main.ChatMessage(role="user", content="Count wounds")],
        thread_id="api-session",
    ))
    assert response["answer"] == "One wound."
    assert response["columns"] == ["wound_count"]
    assert response["rows"] == [{"wound_count": 1}]
    assert response["thread_id"] == "api-session"
