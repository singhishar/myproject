# app.py
import streamlit as st
import os
import tempfile
import sounddevice as sd
import scipy.io.wavfile as wav
import json
import re
import plotly.express as px
from vosk import Model, KaldiRecognizer
from db import run_query
from prompt_builder import build_prompt
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# Load Vosk model
VOSK_MODEL_PATH = "models/vosk-model-small-en-us-0.15"
if not os.path.exists(VOSK_MODEL_PATH):
    st.error("❌ Vosk model not found at: " + VOSK_MODEL_PATH)
    st.stop()
vosk_model = Model(VOSK_MODEL_PATH)

# ---------- AUDIO ----------
def record_audio(duration=5, samplerate=16000):
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
    sd.wait()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
        wav.write(tmpfile.name, samplerate, audio)
        return tmpfile.name

def transcribe_audio(file_path, samplerate=16000):
    recognizer = KaldiRecognizer(vosk_model, samplerate)
    with open(file_path, "rb") as f:
        while True:
            data = f.read(4000)
            if len(data) == 0:
                break
            recognizer.AcceptWaveform(data)
    result = json.loads(recognizer.Result())
    return result.get("text", "").strip()

# ---------- SCHEMA ----------
def get_enhanced_schema():
    tables = run_query("SHOW TABLES", schema_only=True)
    schema_lines = []
    for tbl in tables:
        schema_lines.append(f"Table: {tbl}")
        desc = run_query(f"DESCRIBE {tbl}")
        for _, row in desc.iterrows():
            schema_lines.append(f"  - {row[0]} ({row[1]})")
        schema_lines.append("")
    schema_lines += [
        "Relationships:",
        "  - customer_master.customer_id = card_master.customer_id",
        "  - card_master.card_id = transaction_details.card_id"
    ]
    return "\n".join(schema_lines)

# ---------- SQL GENERATION ----------
def get_sql_from_llm(nl_query):
    schema = get_enhanced_schema()
    prompt = build_prompt(nl_query, schema)
    try:
        response = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}]
        )
        raw = response.choices[0].message.content.strip()
        st.text_area("🔍 Raw LLM output", raw, height=200)

        match = re.search(r"```sql\s*(.*?)\s*```", raw, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        if raw.strip().lower().split()[0] in {"select", "insert", "update", "delete", "with"}:
            return raw.strip()

        lines = raw.splitlines()
        probable_sql = "\n".join([line for line in lines if ";" in line or line.lower().strip().startswith(("select", "with"))])
        if probable_sql:
            return probable_sql.strip()

        st.warning("⚠️ LLM did not return a valid SQL query.")
        return ""
    except Exception as e:
        st.error(f"❌ LLM Error: {e}")
        return ""

# ---------- PIE CHART ----------
def show_pie_chart(result):
    if result.empty:
        return
    cat_cols = result.select_dtypes(include=['object', 'category']).columns
    num_cols = result.select_dtypes(include=['int64', 'float64']).columns
    if len(cat_cols) > 0 and len(num_cols) > 0:
        col1 = st.selectbox("📁 Choose categorical column", cat_cols)
        col2 = st.selectbox("🔢 Choose numeric column", num_cols)
        pie_data = result.groupby(col1)[col2].sum().reset_index()
        fig = px.pie(pie_data, names=col1, values=col2, title=f"{col2} by {col1}")
        st.plotly_chart(fig, use_container_width=True)

# ---------- UI ----------
st.set_page_config(page_title="FinQueryBot", page_icon="🤖", layout="wide")
st.markdown("<h1 style='text-align: center;'>🤖 FinQueryBot</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Ask your database using voice or text</p>", unsafe_allow_html=True)

# ---------- SESSION ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_input" not in st.session_state:
    st.session_state.last_input = ""
if "history" not in st.session_state:
    st.session_state.history = []
if "clear_input_flag" not in st.session_state:
    st.session_state.clear_input_flag = False

# ---------- SIDEBAR ----------
with st.sidebar:
    st.header("📜 History")
    for idx, item in enumerate(st.session_state.history[::-1]):
        if st.button(item, key=f"hist_{idx}"):
            st.session_state.text_input = item
            st.session_state.clear_input_flag = True
            st.rerun()
    if st.button("🧹 Clear All"):
        st.session_state.messages = []
        st.session_state.history = []
        st.session_state.last_input = ""
        st.rerun()

# ---------- INPUT ----------
col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.text_input(
        "Type your query:",
        key="text_input",
        value="" if st.session_state.clear_input_flag else st.session_state.get("text_input", ""),
        label_visibility="collapsed"
    )
    st.session_state.clear_input_flag = False

with col2:
    mic_button = st.button("🎤")

# ---------- HANDLE TEXT ----------
if user_input and user_input != st.session_state.last_input:
    st.session_state.last_input = user_input
    st.session_state.history.append(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    sql = get_sql_from_llm(user_input)
    st.session_state.messages.append({"role": "assistant", "content": sql})
    st.session_state.clear_input_flag = True
    st.rerun()

# ---------- SHOW SQL + RESULT ----------
if st.session_state.last_input and st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
    sql_code = st.session_state.messages[-1]["content"]
    with st.chat_message("assistant"):
        st.code(sql_code or "-- No SQL returned --", language="sql")
        if sql_code.lower().startswith("select"):
            try:
                result = run_query(sql_code)
                st.dataframe(result, use_container_width=True)
                if result.shape == (1, 1):
                    st.success(f"✅ Result: {result.iloc[0, 0]}")
                show_pie_chart(result)
            except Exception as e:
                st.error(f"❌ SQL Execution Error: {e}")

# ---------- MICROPHONE ----------
if mic_button:
    st.info("🎙️ Recording... Please speak.")
    audio_path = record_audio()
    query = transcribe_audio(audio_path)
    if query:
        st.session_state.last_input = query
        st.session_state.history.append(query)
        st.session_state.messages.append({"role": "user", "content": query})
        sql = get_sql_from_llm(query)
        st.session_state.messages.append({"role": "assistant", "content": sql})
        st.rerun()
    else:
        st.warning("⚠️ Could not transcribe voice input.")
