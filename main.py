import os
from groq import Groq
from db import run_query
from prompt_builder import build_prompt
from dotenv import load_dotenv

# Load .env variables
load_dotenv(dotenv_path="C:/Users/HP/myproject/.env")

# Initialize Groq client
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Define your schema (adjust table names/columns as needed)
table_schema = """
customer_master(customer_id,customer_name,email,phone, city)
card_master(card_id, card_number, card_type,expiry_date,customer_id)
transaction_details(txn_id, card_id, txn_date,txn_amount,merchant,txn_type)
"""

# Clean up response from LLM
def clean_sql(sql_raw):
    lines = sql_raw.strip().splitlines()
    lines = [line for line in lines if not line.strip().startswith("```")]
    return "\n".join(lines).strip()

# Query LLM for SQL
def get_sql_from_llm(nl_query):
    prompt = build_prompt(nl_query, table_schema)
    print(f"\n📤 Prompt sent to Groq:\n{prompt}\n")
    try:
        response = groq_client.chat.completions.create(
            model="llama3-70b-8192",
            messages=[{"role": "user", "content": prompt}]
        )
        sql_query = clean_sql(response.choices[0].message.content)
        return sql_query
    except Exception as e:
        print(f"\n❌ Error getting SQL from LLM: {e}")
        return None

# Main app
def main():
    print("✅ App started...\n")
    print("💬 Ask a question about your database (e.g., 'How many transactions are greater than 1000?')\n")

    while True:
        user_input = input("Ask a question (or type 'exit' to quit): ")
        if user_input.lower() == "exit":
            print("👋 Goodbye!")
            break

        sql_query = get_sql_from_llm(user_input)
        if sql_query:
            print(f"\n[Generated SQL]\n{sql_query}")
            try:
                results = run_query(sql_query, fetch=True)
                if results:
                    print("\n[Result]")
                    for row in results:
                        print(row)
                else:
                    print("ℹ️ No results returned.")
            except Exception as e:
                print(f"\n❌ Error running query: {e}")
        else:
            print("⚠️ Failed to generate SQL. Try again.")

if __name__ == "__main__":
    main()
