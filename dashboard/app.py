import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="CustomerIQ", layout="wide")


@st.cache_data(ttl=60)
def get(path: str):
    r = requests.get(f"{API_URL}{path}", timeout=10)
    r.raise_for_status()
    return r.json()


st.title("CustomerIQ: churn overview")

try:
    summary = get("/summary")
    segments = pd.DataFrame(get("/segments"))
except requests.RequestException:
    st.error("Cannot reach the API. Start it with: uvicorn api.main:app")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers scored", f"{summary['scored_customers']:,}")
c2.metric("Flagged", f"{summary['flagged']:,}")
c3.metric("Churners caught", f"{summary['churners_caught']} of {summary['actual_churners']}")
c4.metric("Total cost", f"£{summary['total_cost']:,}")
st.caption(f"Held-out test customers only. Decision threshold: {summary['threshold']}.")

st.subheader("Segments")
display = segments.assign(
    churn_rate=(segments["churn_rate"] * 100).round(1),
    avg_score=segments["avg_score"].round(3),
).rename(columns={"churn_rate": "churn rate %", "avg_score": "avg score"})

left, right = st.columns(2)
left.dataframe(display, hide_index=True, use_container_width=True)
right.bar_chart(display.set_index("segment")["churn rate %"])