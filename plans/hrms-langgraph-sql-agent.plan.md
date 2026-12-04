# HRMS LangGraph SQL Agent Implementation Plan

## Goal

Add a conversational, read-only SQL assistant to the HRMS portal using the same custom LangGraph pattern as the current PodoScan assistant. A user asks a data question, the agent queries only data that user is authorized to see, the chat gives a short evidence-based insight, and the matching records appear once in a results table.

The HRMS project is not present in this workspace. Before coding, inspect its actual framework, database engine, authentication and authorization model, frontend entry points, and existing LLM configuration. Keep the HRMS app's existing stack and conventions; use the decisions below as defaults where the project does not already establish them.

## Target Architecture

- Add a backend SQL agent package with separate state, schema/query, SQL validation, and LangGraph workflow modules. Use `StateGraph` with nodes for question understanding, schema inspection, SQL generation, SQL validation, read-only execution, correction retries, and final response generation.
- Use `ChatGroq` and the HRMS backend's `GROQ_API_KEY` / configurable `GROQ_MODEL` environment settings. Reuse the existing Groq key if the HRMS already has one; never put it in frontend code. Default model value: `openai/gpt-oss-120b`.
- Integrate the compiled graph with the HRMS's existing backend route conventions. Preserve the current request/response shape where possible; add a conversation `thread_id` as an optional field and keep returning natural-language answer, result columns, rows, and row count.
- Reuse the HRMS database driver where practical. Discover tables, columns, types, and foreign-key relationships dynamically at runtime; send the model only the schema selected for the current question and the caller's authorized data views.
- Keep the current portal's assistant entry point and drawer/chat layout. Render query output in a single scrollable table and keep narrative insights separate from row data.

## HRMS Access and Data Safety

- Require the HRMS's existing authenticated principal for every request. Derive tenant, employee, department, and role scope on the server from the authenticated session; ignore client-supplied role or access claims.
- Create a dedicated database account for the agent with `SELECT` access only. Keep it separate from the app's normal write-capable database account.
- Define an explicit table, view, and column allowlist by HRMS role. Exclude secrets and high-risk fields by default, including password hashes, authentication tokens, bank details, government identifiers, and unrestricted compensation data. Add such fields only when the HRMS authorization policy explicitly permits them.
- Enforce row-level access before execution using existing database row-level security or approved database views. If neither exists, use a SQL AST validator to require server-injected scope predicates for every employee or tenant-scoped relation; never rely on prompt instructions or model-generated predicates as authorization.
- Parse generated SQL and permit exactly one `SELECT` statement. Reject DDL/DML, stored procedures, locking clauses, file access, unsafe functions, unapproved schemas/tables/columns, and multi-statement SQL. Cap query time, rows, and response size.
- Pass only the minimum result data needed for a narrative to the LLM. By default, summarize server-computed aggregate statistics and do not send employee-level rows to the final-answer model. Return authorized detail rows directly to the frontend table.
- Scope checkpoint thread IDs to both the authenticated user and client thread ID. Use the same in-memory checkpoint approach as the current project for a single-process v1; document that memory resets on backend restart. Do not share thread state between users.
- Do not log raw employee records, credentials, full generated result payloads, or sensitive user prompts. Log request IDs, node transitions, validation outcomes, retry counts, elapsed time, and row counts.

## Graph State and Flow

Define a `TypedDict` state with the current question, bounded conversation history, authenticated access context, discovered/filtered schema, generated SQL, validation status, query results, result columns, execution error, retry count, and final response.

```text
START
  → understand_question
  → get_authorized_schema
  → generate_sql
  → validate_sql
      ├─ invalid and retries remain → generate_sql
      ├─ invalid and retries exhausted → generate_final_response
      └─ valid → execute_sql
                    ├─ query error and retries remain → generate_sql
                    ├─ query error and retries exhausted → generate_final_response
                    └─ success → generate_final_response
  → END
```

Limit SQL correction to two retries. Include the failed SQL error in the next generation prompt, but return a safe, non-sensitive explanation if retries are exhausted.

## Frontend and API Behavior

- Add the assistant button/drawer using the HRMS portal's existing navigation and visual system; do not redesign unrelated screens.
- Send the question, bounded chat history, and client thread ID. Obtain all permissions from the authenticated request context on the backend.
- Display the assistant's concise insights above the result table. The prose must not reproduce table rows, filenames, employee names, or a Markdown table. Empty results show a clear empty state.
- Keep existing HRMS features and routes working. Do not add any write or edit capability to the SQL assistant.

## Configuration and Dependencies

- Add compatible `langgraph` and `langchain-groq` dependencies to the HRMS backend dependency manifest, preserving its existing lockfile/workflow if present.
- Read `GROQ_API_KEY` and `GROQ_MODEL` from the backend environment. Add separate read-only database credential variables following the HRMS project's naming convention; do not reuse app write credentials.
- Document how to install dependencies, provision the least-privileged DB account/views, run the backend, and configure the model.

## Tests and Acceptance Criteria

- Unit-test schema discovery, SQL generation with mocked model responses, AST validation, row-scope enforcement, query limits, result sanitization, and retry limits.
- Verify read-only behavior by rejecting write/DDL/multi-statement/locking/unapproved-table queries before execution.
- Test permitted and denied HRMS roles, cross-tenant and cross-employee access attempts, prompt-injection attempts, and confirmation that sensitive fields never reach the model or table unless policy allows them.
- Test empty results, database failures, model failures, follow-up questions, thread isolation between users, and the existing FastAPI route contract.
- Verify the drawer shows the narrative once and the records once in a table; confirm no mutation endpoint or generated query can write or edit HRMS data.
- Run backend tests and the existing frontend build/lint checks requested by the HRMS project.

## Assumptions and Defaults

- The target HRMS project is separate and is not available in the current workspace; implementation must begin with its repository-specific architecture and authorization audit.
- Preserve its existing database engine, API framework, auth middleware, and UI toolkit. Use Groq through `ChatGroq` as the model-provider default for this feature.
- The v1 assistant is read-only and scoped to the signed-in employee's authorized HRMS data. Administrative access follows existing HRMS permissions, not special agent privileges.
- Checkpoint memory is in-process and thread-scoped for v1; use a durable checkpointer only if the target deployment requires restart-surviving history and has an approved retention/access policy for conversation data.
