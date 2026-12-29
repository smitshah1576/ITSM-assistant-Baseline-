from functools import lru_cache

import sqlite3
from config import DB_DIR, TABLE_NAME

# Columns with this many distinct values or fewer get their values listed,
# so the model uses the exact spelling and case stored in the data.
MAX_LISTED_VALUES = 15


@lru_cache(maxsize=1)
def get_schema():
    conn = sqlite3.connect(f"file:{DB_DIR / "tickets.db"}?mode=ro", uri=True)
    columns = conn.execute(f"PRAGMA table_info({TABLE_NAME})").fetchall()

    schema = f"Table: {TABLE_NAME}\n\nColumns:\n"

    for col in columns:
        name, col_type = col[1], col[2]
        line = f"- {name} ({col_type})"

        values = conn.execute(
            f'SELECT DISTINCT "{name}" FROM {TABLE_NAME} '
            f'WHERE "{name}" IS NOT NULL LIMIT {MAX_LISTED_VALUES + 1}'
        ).fetchall()

        if 0 < len(values) <= MAX_LISTED_VALUES:
            listed = ", ".join(f"'{v[0]}'" for v in values)
            line += f" -- values: {listed}"

        schema += line + "\n"

    conn.close()

    return schema

# print(get_schema())
