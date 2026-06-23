import streamlit as st
import pickle
import pandas as pd
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Situation Monitoring AI", layout="wide")

st.title("🚀 Situation Monitoring AI Dashboard")

# -----------------------------
# AUTO REFRESH (FIXED)
# -----------------------------
st_autorefresh(interval=1000, key="refresh")

# -----------------------------
# LOAD STATE
# -----------------------------
def load_state():
    try:
        with open("shared_state.pkl", "rb") as f:
            return pickle.load(f)
    except:
        return {}

# -----------------------------
# LOAD LOGS
# -----------------------------
def load_logs():
    try:
        return pd.read_csv("events_log.csv")
    except:
        return pd.DataFrame(columns=["Time", "ObjectID", "Object", "Event"])

state = load_state()
logs = load_logs()

# -----------------------------
# STATS
# -----------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Active Objects", len(state))
col2.metric("Total Events", len(logs))
col3.metric("Loitering", len(logs[logs["Event"] == "LOITER"]))
col4.metric("Movement", len(logs[logs["Event"] == "MOVE"]))

st.divider()

# -----------------------------
# OBJECTS
# -----------------------------
st.subheader("🧠 Active Objects")

data = []
for oid, obj in state.items():
    data.append({
        "ID": oid,
        "Class": obj.get("locked_class", "unknown"),
        "Zone": obj.get("zone", "unknown"),
        "Frames": obj.get("frames_seen", 0)
    })

st.dataframe(data, use_container_width=True)

# -----------------------------
# LOGS
# -----------------------------
st.subheader("📋 Event Log")
st.dataframe(logs.tail(20), use_container_width=True)