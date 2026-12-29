from groq_client import get_groq_client
from .prompt import create_sql_prompt
from .schema import get_schema
from config import GROQ_MODEL


def generate_sql(query):
    schema = get_schema()
    prompt = create_sql_prompt(schema, query)
    print("\n")
    response = get_groq_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_completion_tokens=512,
    )

    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Groq returned an empty or malformed SQL response.")
    return content