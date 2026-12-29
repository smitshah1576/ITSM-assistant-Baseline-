import ollama

from ticket_search.config import LLM_MODEL

SYSTEM = """You are an IT support assistant answering Windows client questions.

Use only the supplied Microsoft support article excerpts. Do not use outside
knowledge or invent commands, procedures, versions, or links.

Give a direct answer with clear steps when the sources support them. Cite the
relevant source after each factual statement, using only the exact citation
labels supplied in the prompt. If the excerpts do not provide enough evidence,
say what cannot be determined. Do not claim that a source supports information
it does not contain.

End with a "References" section listing the relevant articles actually used.
Copy each citation label exactly as supplied in the prompt. Do not include
irrelevant articles or invent references. Keep the entire answer, including
references, under 300 words."""


def source_id(document):
    source_path = document.metadata["source_path"]
    heading = document.metadata.get("heading")
    if heading:
        return "[" + source_path + " | " + heading + "]"
    return "[" + source_path + "]"


def format_source(document):
    text = source_id(document) + "\n"
    text += "Title: " + document.metadata["title"] + "\n"
    text += document.page_content
    return text


def build_prompt(query, results):
    sources = [format_source(document) for document in results]
    ids = [source_id(document) for document in results]
    return (
        "User question:\n" + query
        + "\n\nSources you can cite: " + ", ".join(ids)
        + "\n\nArticle excerpts:\n\n" + "\n\n---\n\n".join(sources)
    )


def resolve(query, results):
    """Print an answer grounded in the retrieved KB article excerpts."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_prompt(query, results)},
    ]
    stream = ollama.chat(
        model=LLM_MODEL,
        messages=messages,
        options={"temperature": 0.3, "num_ctx": 8192},
        stream=True,
    )

    full_text = ""
    for chunk in stream:
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        full_text += piece
    print()
    return full_text
