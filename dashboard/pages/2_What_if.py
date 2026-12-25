import requests
import streamlit as st

from api_client import post
from explain import contribution_chart

st.set_page_config(page_title="CustomerIQ: what-if", layout="wide")
st.title("What-if: score a customer")
st.caption(
    "Enter a customer's details. The API scores them live with the same model and "
    "explanation method used for the stored predictions."
)

with st.form("customer"):
    c1, c2, c3 = st.columns(3)
    country = c1.selectbox("Country", ["France", "Germany", "Spain"])
    gender = c1.selectbox("Gender", ["Female", "Male"])
    age = c1.slider("Age", 18, 92, 40)
    tenure = c2.slider("Tenure (years)", 0, 10, 5)
    balance = c2.number_input("Balance (£)", min_value=0.0, value=0.0, step=1000.0)
    products = c2.selectbox("Number of products", [1, 2, 3, 4])
    credit_score = c3.slider("Credit score", 350, 850, 650)
    salary = c3.number_input("Estimated salary (£)", min_value=0.0, value=100000.0, step=1000.0)
    active = c3.checkbox("Active member", value=True)
    card = c3.checkbox("Has a credit card", value=True)
    submitted = st.form_submit_button("Score this customer")

if submitted:
    payload = {
        "credit_score": credit_score,
        "country": country,
        "gender": gender,
        "age": age,
        "tenure": tenure,
        "balance": balance,
        "products_number": products,
        "credit_card": card,
        "active_member": active,
        "estimated_salary": salary,
    }
    try:
        result = post("/predict", payload)
    except requests.HTTPError as e:
        st.error(f"The API rejected the request: {e.response.text}")
        st.stop()
    except requests.RequestException:
        st.error("Cannot reach the API. Start it with: uvicorn api.main:app")
        st.stop()

    a, b, c = st.columns(3)
    a.metric("Churn score", f"{result['churn_score']:.2f}")
    b.metric("Flagged", "Yes" if result["flagged"] else "No")
    c.metric("Segment", result["segment"])
    st.caption(
        f"Flagged means the score is at or above the decision threshold of {result['threshold']}. "
        "Segments describe typical customers, not strict rules."
    )

    expl = result["explanation"]
    st.write("**Why this score?**")
    st.altair_chart(contribution_chart(expl), width="stretch")
    st.caption(
        f"Starts at the model's baseline of {expl['base_value']:.2f}; the contributions "
        f"add up to the score of {result['churn_score']:.2f}."
    )