import os
import mysql.connector
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )

def run_query(query, schema_only=False):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(query)
        if schema_only:
            return [row[0] for row in cursor.fetchall()]
        elif cursor.description:
            columns = [col[0] for col in cursor.description]
            data = cursor.fetchall()
            return pd.DataFrame(data, columns=columns)
        else:
            conn.commit()
            return pd.DataFrame()
    finally:
        cursor.close()
        conn.close()

