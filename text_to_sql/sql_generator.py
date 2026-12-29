import ollama
from .prompt import create_sql_prompt
from .schema import get_schema
from config import LLM_MODEL


def generate_sql(query):
    schema = get_schema()
    prompt = create_sql_prompt(schema, query)
    print("\n")
    response = ollama.chat(
        model= LLM_MODEL,
        options={
            "temperature": 0
        },
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]