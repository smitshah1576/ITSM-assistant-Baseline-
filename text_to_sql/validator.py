import sqlglot
from sqlglot import exp
import sqlite3

from config import DB_DIR


FORBIDDEN_STATEMENTS = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create
)


def clean_sql(sql):
    """
    Remove markdown formatting from LLM output.
    """

    sql = sql.replace("```sql", "")
    sql = sql.replace("```", "")

    return sql.strip()


def check_single_statement(sql):
    """
    Prevent multiple SQL statements.
    Example:
    SELECT * FROM tickets;
    DROP TABLE tickets;
    """

    try:
        statements = sqlglot.parse(sql, read="sqlite")

    except Exception as e:
        return False, f"SQL parsing error: {e}"

    if len(statements) > 1:
        return False, "Multiple SQL statements detected"

    return True, None


def check_statement_type(sql):
    """
    Allow only SELECT queries.
    """

    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")

    except Exception as e:
        return False, f"SQL parsing error: {e}"


    if isinstance(parsed, exp.Select):
        return True, None

    if isinstance(parsed, exp.Union):
        return True, None


    return False, "Only SELECT queries are allowed"


def check_forbidden_operations(sql):
    """
    Block modification operations.
    """

    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")

    except Exception:
        return False, "Invalid SQL"


    for statement in parsed.walk():

        if isinstance(statement, FORBIDDEN_STATEMENTS):
            return False, f"Forbidden operation: {type(statement).__name__}"


    return True, None



def get_allowed_tables():

    conn = sqlite3.connect(f"file:{DB_DIR / "tickets.db"}?mode=ro", uri=True)

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT name 
        FROM sqlite_master 
        WHERE type='table'
        """
    )

    tables = [
        row[0]
        for row in cursor.fetchall()
    ]

    conn.close()

    return tables



def check_tables(sql):
    """
    Check whether generated SQL uses existing tables.
    """

    allowed_tables = get_allowed_tables()

    parsed = sqlglot.parse_one(sql, read="sqlite")

    cte_names = {cte.alias for cte in parsed.find_all(exp.CTE)}

    used_tables = [
        table.name
        for table in parsed.find_all(exp.Table)
        if table.name not in cte_names
    ]


    for table in used_tables:

        if table not in allowed_tables:
            return False, f"Unknown table: {table}"


    return True, None



def validate_sql(sql):

    """
    Main validation pipeline.
    """

    sql = clean_sql(sql)


    checks = [
        check_single_statement,
        check_statement_type,
        check_forbidden_operations,
        check_tables
    ]


    for check in checks:

        valid, error = check(sql)

        if not valid:
            if error.startswith("Only SELECT") or error.startswith("Forbidden") or error.startswith("Multiple"):
                return False, error, sql, False
            else:
                return False, error, sql, True


    return True, None, sql, False