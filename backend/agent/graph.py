"""Custom LangGraph workflow for safe natural-language SQL queries."""

import json
import logging
import os
import re
from decimal import Decimal
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .database import execute_read_query, inspect_schema
from .sql_safety import validate_select
from .state import SQLAgentState

logger = logging.getLogger(__name__)
MAX_SQL_RETRIES = 2
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def _model() -> ChatGroq:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing from the backend environment.")
    return ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)


def _history_prompt(history: list[dict[str, str]]) -> str:
    return "\n".join(
        f"{item.get('role', 'user')}: {item.get('content', '')[:1500]}"
        for item in history[-8:]
        if item.get("role") in {"user", "assistant"}
    )


def _summarize_rows(rows: list[dict], columns: list[str]) -> dict:
    """Build aggregate-only context so the prose response won't repeat the UI table."""
    summary: dict = {"row_count": len(rows), "numeric_columns": {}, "category_distributions": {}}
    if not rows:
        return summary

    for column in columns:
        name = column.lower()
        if name in {"id", "filename", "created_at"} or name.endswith("_id"):
            continue
        values = [row.get(column) for row in rows if row.get(column) is not None]
        if not values:
            continue
        numeric_values = [
            float(value) for value in values
            if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)
        ]
        if len(numeric_values) == len(values):
            summary["numeric_columns"][column] = {
                "min": round(min(numeric_values), 4),
                "max": round(max(numeric_values), 4),
                "average": round(sum(numeric_values) / len(numeric_values), 4),
            }
            continue
        frequencies = {}
        for value in values:
            if isinstance(value, str) and len(value) <= 80:
                frequencies[value] = frequencies.get(value, 0) + 1
        if frequencies and len(frequencies) <= 10:
            summary["category_distributions"][column] = frequencies
    return summary


def _remove_markdown_table(text: str) -> str:
    lines = text.splitlines()
    kept = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            continue
        if re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?", stripped):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def understand_question(state: SQLAgentState) -> dict:
    logger.info("SQL agent received a question (chars=%d)", len(state["user_question"]))
    is_greeting = re.fullmatch(
        r"\s*(hi|hello|hey|thanks|thank you|who are you)[!.?,\s]*",
        state["user_question"],
        re.IGNORECASE,
    )
    return {
        "requires_database": not bool(is_greeting),
        "execution_error": "",
        "schema_error": "",
    }


def get_database_schema(state: SQLAgentState) -> dict:
    try:
        schema = inspect_schema()
        if not schema["tables"]:
            return {"database_schema": schema, "schema_error": "No readable application tables were found."}
        logger.info("SQL agent inspected schema (tables=%d)", len(schema["tables"]))
        return {"database_schema": schema, "schema_error": ""}
    except Exception as exc:
        logger.exception("SQL agent schema inspection failed (%s)", type(exc).__name__)
        return {"schema_error": str(exc)}


def generate_sql(state: SQLAgentState) -> dict:
    question = state["user_question"]
    below_match = re.search(
        r"(?:\b(?:below|under|less than)\s*(\d+(?:\.\d+)?)\s*%?\s*(?:severity)?|"
        r"\bseverity\s+(?:below|under|less than)\s*(\d+(?:\.\d+)?)\s*%?)",
        question,
        re.IGNORECASE,
    )
    if below_match and re.search(r"\b(wounds?|ulcers?|scans?|predictions?)\b", question, re.IGNORECASE):
        threshold = float(next(group for group in below_match.groups() if group is not None)) / 100.0
        if 0 <= threshold <= 1 and "predictions" in state["database_schema"]["tables"]:
            return {
                "generated_sql": (
                    "SELECT COUNT(*) AS wound_count, "
                    f"{threshold * 100:g} AS severity_threshold_percent FROM predictions "
                    f"WHERE severity_score IS NOT NULL AND severity_score < {threshold:g}"
                ),
                "validation_status": "pending",
                "execution_error": "",
            }

    history = _history_prompt(state.get("conversation_history", []))
    prior_error = state.get("execution_error") or "None"
    response = _model().invoke([
        SystemMessage(content=(
            "You generate one MySQL SELECT statement for a read-only database assistant. "
            "Use only the supplied table and column names. Never query image payloads. "
            "Return only SQL text, with no markdown or explanation. Include a numeric LIMIT of at most 100 "
            "for row-returning queries. Do not use comments, semicolons, locking clauses, or unsafe functions. "
            "If a previous execution error is supplied, correct the query accordingly.\n"
            f"Schema: {json.dumps(state.get('database_schema', {}))}\n"
            f"Previous query error: {prior_error}"
        )),
        HumanMessage(content=(
            f"Conversation so far:\n{history or '(none)'}\n\n"
            f"Current question: {question}"
        )),
    ])
    sql = str(response.content).strip()
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
    logger.info("SQL agent generated a candidate query")
    return {"generated_sql": sql, "validation_status": "pending", "execution_error": ""}


def validate_sql(state: SQLAgentState) -> dict:
    try:
        allowed_tables = set(state.get("database_schema", {}).get("tables", {}))
        sql = validate_select(state.get("generated_sql", ""), allowed_tables)
        logger.info("SQL agent validation passed")
        return {"generated_sql": sql, "validation_status": "valid", "execution_error": ""}
    except ValueError as exc:
        retries = state.get("retry_count", 0) + 1
        logger.warning("SQL agent rejected candidate SQL (attempt=%d)", retries)
        return {
            "validation_status": "invalid",
            "execution_error": str(exc),
            "retry_count": retries,
        }


def execute_sql(state: SQLAgentState) -> dict:
    try:
        columns, rows = execute_read_query(state["generated_sql"])
        logger.info("SQL agent query executed (rows=%d)", len(rows))
        return {
            "result_columns": columns,
            "query_results": rows,
            "execution_error": "",
            "validation_status": "executed",
        }
    except Exception as exc:
        retries = state.get("retry_count", 0) + 1
        logger.warning("SQL agent query failed (attempt=%d, type=%s)", retries, type(exc).__name__)
        return {
            "execution_error": str(exc)[:500],
            "retry_count": retries,
            "validation_status": "execution_error",
        }


def generate_final_response(state: SQLAgentState) -> dict:
    error = state.get("schema_error") or state.get("execution_error")
    if not state.get("requires_database", True):
        answer = "I'm the application's read-only data assistant. Ask me a question about the data stored in this app."
    elif error:
        answer = (
            "I couldn't complete a safe read-only query after "
            f"{state.get('retry_count', 0)} correction attempt(s). Details: {error}"
        )
    elif "wound_count" in state.get("result_columns", []):
        row = (state.get("query_results") or [{}])[0]
        count = row.get("wound_count", 0)
        threshold = row.get("severity_threshold_percent", 0)
        answer = f"{count} wounds have a severity score below {threshold:g}%."
    else:
        result_summary = _summarize_rows(
            state.get("query_results", []),
            state.get("result_columns", []),
        )
        response = _model().invoke([
            SystemMessage(content=(
                "Explain the results in 2-4 concise prose sentences using only the supplied aggregate summary. "
                "Describe meaningful patterns, ranges, averages, or category counts when available. "
                "Do not reproduce individual records, filenames, IDs, columns, SQL, JSON, Markdown tables, or row-by-row lists; "
                "the application displays detailed rows separately. State when no rows matched and never invent facts."
            )),
            HumanMessage(content=json.dumps({
                "question": state["user_question"],
                "aggregate_summary": result_summary,
            }, default=str)),
        ])
        answer = _remove_markdown_table(str(response.content).strip())
        answer = answer or "The query completed. See the results table for matching rows."

    history = state.get("conversation_history", [])
    updated_history = (history + [
        {"role": "user", "content": state["user_question"]},
        {"role": "assistant", "content": answer},
    ])[-16:]
    return {"final_response": answer, "conversation_history": updated_history}


def _after_schema(state: SQLAgentState) -> Literal["generate_sql", "generate_final_response"]:
    return "generate_final_response" if state.get("schema_error") else "generate_sql"


def _after_understanding(state: SQLAgentState) -> Literal["get_database_schema", "generate_final_response"]:
    return "get_database_schema" if state.get("requires_database") else "generate_final_response"


def _after_validation(state: SQLAgentState) -> Literal["execute_sql", "generate_sql", "generate_final_response"]:
    if state.get("validation_status") == "valid":
        return "execute_sql"
    if state.get("retry_count", 0) < MAX_SQL_RETRIES:
        return "generate_sql"
    return "generate_final_response"


def _after_execution(state: SQLAgentState) -> Literal["generate_final_response", "generate_sql"]:
    if state.get("validation_status") == "executed":
        return "generate_final_response"
    if state.get("retry_count", 0) < MAX_SQL_RETRIES:
        return "generate_sql"
    return "generate_final_response"


def build_sql_agent():
    workflow = StateGraph(SQLAgentState)
    workflow.add_node("understand_question", understand_question)
    workflow.add_node("get_database_schema", get_database_schema)
    workflow.add_node("generate_sql", generate_sql)
    workflow.add_node("validate_sql", validate_sql)
    workflow.add_node("execute_sql", execute_sql)
    workflow.add_node("generate_final_response", generate_final_response)

    workflow.add_edge(START, "understand_question")
    workflow.add_conditional_edges("understand_question", _after_understanding)
    workflow.add_conditional_edges("get_database_schema", _after_schema)
    workflow.add_edge("generate_sql", "validate_sql")
    workflow.add_conditional_edges("validate_sql", _after_validation)
    workflow.add_conditional_edges("execute_sql", _after_execution)
    workflow.add_edge("generate_final_response", END)

    return workflow.compile(checkpointer=InMemorySaver())


sql_agent = build_sql_agent()
