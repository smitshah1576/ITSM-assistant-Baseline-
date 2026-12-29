from functools import lru_cache

from groq import Groq

from config import GROQ_API_KEY


@lru_cache(maxsize=1)
def get_groq_client() -> Groq:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add your key to the project .env file."
        )
    return Groq(api_key=GROQ_API_KEY)
