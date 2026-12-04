# Task: Refactor Existing FastAPI SQL Chatbot into a LangGraph Custom SQL Agent

Act as a Senior Python AI Engineer specializing in LangGraph, LLM-powered SQL agents, FastAPI, and database architecture.

I already have an existing application containing a chatbot that communicates with a database through FastAPI. I want to upgrade its backend architecture to use a **custom SQL Agent built with LangGraph**.

Your task is to understand my existing application and integrate LangGraph into it without unnecessarily changing the existing application.

## 1. First: Analyze the Existing Application

Before modifying anything:

- Inspect the complete project directory and understand its architecture.
- Identify the existing FastAPI endpoints and chatbot implementation.
- Identify how the LLM is currently integrated.
- Identify the existing database connection mechanism.
- Understand how user messages are received and how SQL queries are generated and executed.
- Identify the frontend-to-backend communication flow.
- Identify existing environment variables and configuration files.

Do not immediately start rewriting files.

First, provide a brief explanation of the current architecture and a proposed migration plan.

## 2. Target Architecture

Replace the existing direct chatbot-to-database interaction with a custom LangGraph SQL Agent.

Use LangGraph's StateGraph API.

Implement the following graph nodes:

### Node 1: Understand User Question
- Receive the user's natural language question.
- Understand the user's intent.
- Consider conversation history when available.
- Identify whether the question requires database access.

### Node 2: Get Database Schema
- Dynamically retrieve database schema information.
- Identify available tables, columns, relationships, and data types.
- Provide only relevant schema information to the LLM.
- Do not hardcode database schema into the prompt.

### Node 3: Generate SQL
- Convert the natural language question into a valid SQL query.
- Use the actual database schema.
- Handle JOINs, aggregations, filtering, sorting, grouping, and subqueries when necessary.
- Generate SQL compatible with the existing database engine.
- Never assume tables or columns that do not exist.

### Node 4: Validate SQL
- Validate generated SQL before execution.
- Allow only read-only SELECT queries initially.
- Block INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, and other destructive operations.
- Prevent multiple-statement execution.
- Apply query execution limits.
- Do not rely solely on LLM-generated safety checks.

### Node 5: Execute SQL
- Execute the validated SQL using the existing database connection infrastructure wherever possible.
- Return structured query results.
- Handle empty results and database errors properly.
- Avoid exposing database credentials or sensitive internal information.

### Node 6: Handle SQL Errors
- If SQL execution fails, pass the error information back to the SQL generation node.
- Allow the agent to correct and regenerate the query.
- Implement a maximum retry limit to prevent infinite loops.
- Provide meaningful error handling when retries are exhausted.

### Node 7: Generate Final Response
- Convert database results into a clear natural-language response.
- Answer based on actual query results.
- Never fabricate database records or statistics.
- If the question cannot be answered using available data, explain why.

## 3. LangGraph State Management

Create a dedicated AgentState using TypedDict.

Include fields such as:

- user_question
- conversation_history
- database_schema
- generated_sql
- validation_status
- query_results
- execution_error
- retry_count
- final_response

Use appropriate LangGraph conditional edges to control execution.

Expected workflow:

START
  → Understand Question
  → Get Schema
  → Generate SQL
  → Validate SQL
  → Execute SQL
      → If successful: Generate Response
      → If failed: Retry SQL Generation (within retry limit)
  → END

Add conditional routing wherever necessary.

## 4. LLM Integration

Inspect my existing LLM integration first.

Preserve the current LLM provider and API configuration unless there is a compelling technical reason to change it.

If the application already uses Groq, continue using Groq.

Use the appropriate LangChain integration for the existing provider and configure the model through environment variables.

Do not hardcode API keys or model names throughout the application.

## 5. Database Integration

Preserve the existing database type and connection configuration.

Use the existing database connection infrastructure if it is suitable.

Prefer SQLAlchemy for database connectivity if a change is necessary.

Requirements:
- Dynamic schema inspection.
- Efficient connection management.
- Parameterized queries where applicable.
- Read-only database credentials wherever possible.
- Proper exception handling.
- Query timeouts and result-size limits.

## 6. Conversation Memory

Implement conversation-aware SQL querying.

Examples:

User: Show all employees.

User: Which of them earn more than 50000?

The agent should understand that "them" refers to the employees returned in the previous conversation.

Use LangGraph checkpointing and thread IDs to maintain conversation state.

Do not mix conversation histories between different users or sessions.

## 7. FastAPI Integration

Keep FastAPI as the backend API framework.

Integrate the compiled LangGraph agent into the existing chatbot endpoints.

Requirements:
- Preserve existing API routes and request/response formats wherever possible.
- Maintain frontend compatibility.
- Keep asynchronous execution compatible with FastAPI.
- Handle multiple concurrent user sessions.
- Avoid recompiling the graph for every incoming request.
- Add appropriate logging and exception handling.

Do not introduce unnecessary API endpoints or change the frontend unless required.

## 8. Code Organization

Organize the implementation cleanly.

Suggested structure (adapt it to my existing project rather than blindly creating new folders):

app/
    agent/
        state.py
        graph.py
        nodes.py
        edges.py
        prompts.py
        sql_validator.py
    database/
        connection.py
        schema.py
        executor.py
    services/
        chatbot_service.py
    routes/
        chatbot.py

Keep responsibilities separated and avoid putting the entire agent implementation in one Python file.

## 9. Logging and Observability

Implement useful logging for:

- Incoming user questions.
- Schema retrieval.
- Generated SQL.
- SQL validation results.
- Query execution status.
- Retry attempts.
- Final response generation.

Never log API keys, passwords, or sensitive database records.

Make the agent execution flow easy to debug.

## 10. Testing

Create tests for:

- SQL generation.
- Schema retrieval.
- SQL validation.
- Successful SQL execution.
- Invalid SQL rejection.
- SQL execution failures.
- Automatic SQL correction.
- Retry limits.
- Follow-up questions.
- Conversation isolation.
- FastAPI endpoint compatibility.

Use mocked LLM responses where appropriate so tests do not require paid API calls.

## 11. Important Constraints

- Do not redesign or modify the existing frontend.
- Do not unnecessarily change the existing FastAPI endpoints.
- Do not remove existing functionality.
- Do not replace the existing LLM provider without justification.
- Do not hardcode database schema.
- Do not use unrestricted database execution.
- Do not implement a basic linear chain and call it a custom LangGraph agent.
- Use actual LangGraph StateGraph, nodes, conditional edges, and checkpointing.
- Avoid unnecessary dependencies.
- Follow the existing coding conventions.

## 12. Implementation Process

Follow these phases:

Phase 1: Analyze the existing codebase and explain the current architecture.

Phase 2: Propose the migration architecture and identify the files that need modification.

Phase 3: Implement the LangGraph SQL Agent.

Phase 4: Integrate the agent into the existing FastAPI chatbot endpoints.

Phase 5: Add conversation memory, error handling, and SQL security.

Phase 6: Run tests and resolve integration issues.

Phase 7: Provide documentation explaining the new architecture, graph execution flow, environment variables, dependencies, and how to run the application.

**Important:** Work with my existing application, not a newly generated application. Preserve existing functionality and make incremental changes. Do not delete or overwrite existing files without understanding their purpose. If you encounter an ambiguity that could cause a breaking change, explain it before proceeding.