import altair as alt
import pandas as pd

BINARY = {"active_member", "credit_card"}


def fmt(feature, value):
    if isinstance(value, bool) or feature in BINARY:
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.0f}"
    return str(value)


def contribution_chart(explanation):
    contrib = pd.DataFrame(explanation["contributions"])
    contrib["label"] = [
        f"{f} = {fmt(f, v)}" for f, v in zip(contrib["feature"], contrib["value"])
    ]
    return (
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