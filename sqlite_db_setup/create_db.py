import sqlite3
import pandas as pd
from config import DATA_DIR, DB_DIR

df = pd.read_parquet(DATA_DIR / "train.parquet")
conn = sqlite3.connect(DB_DIR / "tickets.db")


df.to_sql(
    "tickets",
    conn,
    if_exists="replace",
    index=False
) #table name: tickets

conn.close()