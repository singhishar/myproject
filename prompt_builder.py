def build_prompt(user_query, schema):
    return f"""
You are an AI assistant that converts natural language into SQL queries.
Use the following database schema:

{schema}

Natural Language Query: "{user_query}"

Generate the correct SQL query.
Output only the SQL code, wrapped in ```sql ... ```.
""".strip()
