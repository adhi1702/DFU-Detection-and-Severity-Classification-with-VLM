"""Read-only MySQL schema inspection and query execution for the SQL agent."""

import os

import mysql.connector


IMAGE_COLUMNS = {"image_base64", "image", "image_data", "photo", "blob"}


def connect_readonly():
    username = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")
    if not username or not password:
        raise RuntimeError(
            "SQL assistant is not configured. Set DB_USER and DB_PASSWORD "
            "to a dedicated MySQL account with SELECT-only privileges."
        )
    database = os.getenv("DB_NAME")
    if not database:
        raise RuntimeError("DB_NAME is missing from the backend configuration.")
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=username,
        password=password,
        database=database,
        connection_timeout=8,
        read_timeout=20,
        write_timeout=10,
    )


def inspect_schema():
    conn = connect_readonly()
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT TABLE_NAME, COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE "
            "FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_SCHEMA = %s "
            "ORDER BY TABLE_NAME, ORDINAL_POSITION",
            (os.getenv("DB_NAME"),),
        )
        tables: dict[str, list[dict[str, str]]] = {}
        for row in cursor.fetchall():
            if row["COLUMN_NAME"].lower() in IMAGE_COLUMNS:
                continue
            tables.setdefault(row["TABLE_NAME"], []).append({
                "name": row["COLUMN_NAME"],
                "type": row["COLUMN_TYPE"],
                "nullable": row["IS_NULLABLE"] == "YES",
            })

        cursor.execute(
            "SELECT TABLE_NAME, COLUMN_NAME, REFERENCED_TABLE_NAME, "
            "REFERENCED_COLUMN_NAME FROM INFORMATION_SCHEMA.KEY_COLUMN_USAGE "
            "WHERE TABLE_SCHEMA = %s AND REFERENCED_TABLE_NAME IS NOT NULL",
            (os.getenv("DB_NAME"),),
        )
        relationships = [
            {
                "table": row["TABLE_NAME"],
                "column": row["COLUMN_NAME"],
                "references_table": row["REFERENCED_TABLE_NAME"],
                "references_column": row["REFERENCED_COLUMN_NAME"],
            }
            for row in cursor.fetchall()
        ]
        cursor.close()
        return {"tables": tables, "relationships": relationships}
    finally:
        conn.close()


def execute_read_query(query: str, max_rows: int = 100):
    conn = connect_readonly()
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(query)
        raw_rows = cursor.fetchmany(max_rows)
        columns = [
            item[0] for item in (cursor.description or [])
            if item[0].lower() not in IMAGE_COLUMNS
        ]
        rows = []
        for row in raw_rows:
            rows.append({
                key: (value.isoformat() if hasattr(value, "isoformat") else
                      value[:1000] if isinstance(value, str) and len(value) > 1000 else value)
                for key, value in row.items()
                if key.lower() not in IMAGE_COLUMNS
                and not isinstance(value, (bytes, bytearray, memoryview))
            })
        cursor.close()
        return columns, rows
    finally:
        conn.close()
