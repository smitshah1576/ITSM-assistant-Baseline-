import sqlite3
from config import DATA_DIR, DB_DIR

conn = sqlite3.connect(f"file:{DB_DIR / "tickets.db"}?mode=ro", uri=True)
cursor = conn.cursor()

cursor.execute("SELECT count(*) FROM tickets")

schema = cursor.fetchall()

print(schema)

conn.close()