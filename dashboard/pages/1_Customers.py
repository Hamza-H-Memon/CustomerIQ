import math

import altair as alt
import pandas as pd
import requests
import streamlit as st

from api_client import get

st.set_page_config(page_title="CustomerIQ: customers", layout="wide")
st.title("Customers")

try:
    segment_names = [s["segment"] for s in get("/segments")]
except requests.RequestException:
    st.error("Cannot reach the API. Start it with: uvicorn api.main:app")
    st.stop()

segment = st.sidebar.selectbox("Segment", ["All"] + segment_names)
flag = st.sidebar.radio("Flag", ["All", "Flagged", "Not flagged"])
page_size = st.sidebar.selectbox("Rows per page", [25, 50, 100], index=1)

filters = {}
if segment != "All":
    filters["segment"] = segment
if flag != "All":
    filters["flagged"] = "true" if flag == "Flagged" else "false"

total = get("/customers", {**filters, "limit": 1})["total"]
pages = max(1, math.ceil(total / page_size))
page = st.sidebar.number_input(
    "Page", min_value=1, max_value=pages, value=1,
    key=f"page-{segment}-{flag}-{page_size}",
)

data = get("/customers", {**filters, "limit": page_size, "offset": (page - 1) * page_size})
rows = pd.DataFrame(data["items"])

st.write(f"{total:,} customers match. Page {page} of {pages}, highest risk first.")
if rows.empty:
    st.info("No customers match these filters.")
    st.stop()

shown = rows.assign(churn_score=rows["churn_score"].round(2), balance=rows["balance"].round(0))
st.dataframe(shown, hide_index=True, use_container_width=True)

st.divider()
selected = st.selectbox("Open a customer", rows["customer_id"])
detail = get(f"/customers/{selected}")

BINARY = {"active_member", "credit_card"}


def fmt(feature, value):
    if isinstance(value, bool) or feature in BINARY:
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.0f}"
    return str(value)


a, b, c, d = st.columns(4)
a.metric("Churn score", f"{detail['churn_score']:.2f}")
b.metric("Flagged", "Yes" if detail["flagged"] else "No")
c.metric("Segment", detail["segment"])
d.metric("Actually churned", "Yes" if detail["churned"] else "No")

left, right = st.columns([1, 2])

profile = {
    "Country": detail["country"],
    "Gender": detail["gender"],
    "Age": detail["age"],
    "Tenure (years)": detail["tenure"],
    "Balance": f"£{detail['balance']:,.0f}",
    "Products": detail["products_number"],
    "Active member": "Yes" if detail["active_member"] else "No",
    "Credit card": "Yes" if detail["credit_card"] else "No",
    "Credit score": detail["credit_score"],
    "Estimated salary": f"£{detail['estimated_salary']:,.0f}",
}
left.write("**Profile**")
left.table(pd.Series(profile).astype(str).to_frame("Value"))

expl = detail["explanation"]
contrib = pd.DataFrame(expl["contributions"])
contrib["label"] = [fmt(f, v) for f, v in zip(contrib["feature"], contrib["value"])]
contrib["label"] = contrib["feature"] + " = " + contrib["label"]

chart = (
    alt.Chart(contrib[["label", "contribution"]])
    .mark_bar()
    .encode(
        x=alt.X("contribution:Q", title="Pushes toward churn (+) or away from churn (-)"),
        y=alt.Y("label:N", sort=None, title=None),
        color=alt.condition(
            alt.datum.contribution > 0, alt.value("#d62728"), alt.value("#1f77b4")
        ),
        tooltip=["label", "contribution"],
    )
)
right.write("**Why this score?**")
right.altair_chart(chart, use_container_width=True)
right.caption(
    f"Starts at the model's baseline of {expl['base_value']:.2f}; "
    f"the contributions add up to the score of {detail['churn_score']:.2f}."
)