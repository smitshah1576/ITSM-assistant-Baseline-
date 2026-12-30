import sqlite3

from text_to_sql.sql_generator import generate_sql
from config import DB_DIR, GROQ_MODEL
from groq_client import get_groq_client
from text_to_sql.validator import validate_sql


MAX_RESULT_ROWS = 100


def generate_validated_sql(question):
    try:
        sql = generate_sql(question)
    except Exception as exc:
        print(f"Error generating SQL: {exc}")
        return None

    if sql.strip() == "CANNOT_ANSWER":
        print("Sorry, I can't answer that.")
        return None

    try:
        valid, error, sql, retryable = validate_sql(sql)
    except Exception as exc:
        print(f"Error validating SQL: {exc}")
        return None
    if valid:
        return sql

    if not retryable:
        print(f"Error: {error}")
        return None

    retry_question = (
        f"{question}\n\nprevious response:\n{sql}\n"
        f"Error:\n{error}"
    )
    try:
        sql = generate_sql(retry_question)
    except Exception as exc:
        print(f"Error generating SQL retry: {exc}")
        return None

    if sql.strip() == "CANNOT_ANSWER":
        print("Sorry, I can't answer that.")
        return None

    try:
        valid, error, sql, retryable = validate_sql(sql)
    except Exception as exc:
        print(f"Error validating SQL retry: {exc}")
        return None
    if not valid:
        print(f"Error: {error}")
        return None

    return sql


def answer_question(question, sql, cursor):
    try:
        cursor.execute(sql)
        rows = cursor.fetchmany(MAX_RESULT_ROWS + 1)
    except sqlite3.Error as exc:
        print(f"Error executing SQL: {exc}")
        return

    truncated = len(rows) > MAX_RESULT_ROWS
    response = rows[:MAX_RESULT_ROWS]

    try:
        answer = get_groq_client().chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You receive a user question, the generated SQLite query, "
                        "and the final SQL query output. Convert the SQL output "
                        "into a natural-language response to the user question."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"\n\nquestion:\n{question}\n\n"
                        f"sql query:\n{sql}\n\n"
                        f"sql output:\n{response}"
                        + (
                            f"\nThe result was truncated to {MAX_RESULT_ROWS} rows."
                            if truncated
                            else ""
                        )
                    ),
                },
            ],
            temperature=0.3,
            max_completion_tokens=1000,
        )
        content = answer.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Groq returned an empty or malformed response")
    except (KeyError, ValueError, TypeError) as exc:
        print(f"Error interpreting Groq response: {exc}")
        return
    except Exception as exc:
        print(f"Error generating natural-language answer: {exc}")
        return

    print(sql)
    print(response)
    print(content)


def main():
    try:
        database_path = (DB_DIR / "tickets.db").resolve()
        database_uri = database_path.as_uri() + "?mode=ro"
        conn = sqlite3.connect(database_uri, uri=True)
    except sqlite3.Error as exc:
        print(f"Error opening database: {exc}")
        return

    try:
        cursor = conn.cursor()
        while True:
            try:
                question = input("Enter your query (enter q to quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if question.casefold() == "q":
                break
            if not question:
                continue

            sql = generate_validated_sql(question)
            if sql is not None:
                answer_question(question, sql, cursor)
    finally:
        conn.close()


if __name__ == "__main__":
    main()



