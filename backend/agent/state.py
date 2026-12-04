from typing import Any, TypedDict


class SQLAgentState(TypedDict, total=False):
    user_question: str
    conversation_history: list[dict[str, str]]
    database_schema: dict[str, Any]
    requires_database: bool
    generated_sql: str
    validation_status: str
    query_results: list[dict[str, Any]]
    result_columns: list[str]
    execution_error: str
    schema_error: str
    retry_count: int
    final_response: str
