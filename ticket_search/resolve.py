# Turn search results into a final resolution with the configured Groq model.
from groq_client import get_groq_client

from config import GROQ_MODEL

SYSTEM = """You are an IT support agent producing a resolution for a customer's issue.

Use only the past tickets supplied under "Sources". Do not use external knowledge or invent facts.

Rules:
- Start with a likely cause only when the supplied tickets support it.
- Give clear numbered steps, each starting with an action verb.
- Base the steps on the supplied Agent answers and confirmed ticket details.
- After each step, cite only the relevant ticket IDs exactly as shown, for example [Ticket 123].
- Do not cite ticket IDs that do not support that step.
- Treat retrieval scores as ranking information, not as proof that a ticket is relevant.
- If the supplied tickets do not fit the issue or do not contain enough evidence, clearly say that and do not fabricate a fix.
- End with when to escalate to a higher support tier.
- Finish with a "References" section listing the relevant tickets actually used, using their exact IDs in the format [Ticket 123]. Do not include irrelevant tickets or invent IDs.
- Do not invent versions, links, phone numbers, names, or procedures.
- Keep the response under 250 words, including references."""


def source_id(result):
    # How a source is labelled in the prompt and cited in the answer
    return "[Ticket " + result["id"] + "]"


def format_source(result):
    rrf_score = str(round(result["rrf_score"], 4))
    text = source_id(result) + " Past ticket (RRF score " + rrf_score + ")\n"
    text += result["document"] + "\n\nAgent answer:\n" + result["answer"]
    return text


def build_prompt(query, results):
    sources = [format_source(result) for result in results]
    # The real ids, so the model has correct ones to copy instead of inventing them
    ids = [source_id(result) for result in results]
    return (
        "Customer issue:\n" + query
        + "\n\nIds you can cite: " + ", ".join(ids)
        + "\n\nSources:\n\n" + "\n\n---\n\n".join(sources)
    )


def resolve(query, results):
    """Print the resolution as the model writes it, and return the full text."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_prompt(query, results)},
    ]
    stream = get_groq_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.3,
        max_completion_tokens=400,
        stream=True,  # 
    )

    full_text = ""
    for chunk in stream:
        if not chunk.choices:
            continue
        piece = chunk.choices[0].delta.content
        if not piece:
            continue
        print(piece, end="", flush=True)
        full_text += piece
    print()
    return full_text
