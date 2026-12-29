def create_sql_prompt(schema, question):

    return f"""
    You are an expert SQL query generator.

    Database schema:
    {schema}

    Rules:
    - generate only SELECT queries.
    - Use SQLite syntax.
    - Do not explain
    - Do not use markdown code blocks.
    - If the question asks to modify, delete, insert or update data, or cannot be answered
      from the schema, respond with exactly: CANNOT_ANSWER
    
    Question:
    {question}
"""