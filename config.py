from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
DB_DIR = ROOT / "sqlite_db"
TABLE_NAME = "tickets"
LLM_MODEL = "qwen2.5:7b"