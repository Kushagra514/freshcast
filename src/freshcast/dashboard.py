"""Planner dashboard (Streamlit). Talks to the FastAPI service, so it shows exactly what production serves.

uv run uvicorn freshcast.api:app --port 8000
uv run streamlit run src/freshcast/dashboard.py
"""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("FRESHCAST_API", "http://localhost:8000")

st.set_page_config(page_title="FreshCast planner", layout="wide")
st.title("FreshCast: replenishment planner")


@st.cache_data(ttl=300)
def get(path: str):
    r = requests.get(f"{API}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


health = get("/health")
st.caption(f"{health['series']:,} store×SKU series · forecast made after {health['forecast_origin']}")

tab_sku, tab_drift = st.tabs(["SKU plan & what-if", "Monitoring"])

with tab_sku:
    c1, c2 = st.columns(2)
    store_id = c1.number_input("store_id", min_value=0, value=0, step=1)
    product_id = c2.number_input("product_id", min_value=0, value=0, step=1)
    try:
        fc = get(f"/forecast/{int(store_id)}/{int(product_id)}")
    except requests.HTTPError:
        st.warning("Unknown store/product pair")
        st.stop()
    df = pd.DataFrame({k: fc[k] for k in ("dates", "p10", "p50", "p90", "order_up_to")}).set_index("dates")
    st.subheader("Next 7 days")
    st.line_chart(df[["p10", "p50", "p90", "order_up_to"]])
    st.dataframe(df.style.format("{:.2f}"), use_container_width=True)

    st.subheader("What if…")
    w1, w2, w3, w4 = st.columns(4)
    disc = w1.slider("price ratio (1 = full price)", 0.5, 1.0, 1.0, 0.05)
    rain = w2.slider("rain (mm)", 0.0, 40.0, 0.0, 1.0)
    holiday = w3.checkbox("holiday")
    promo = w4.checkbox("promotion")
    days = st.multiselect("apply to horizons", list(range(1, 8)), default=list(range(1, 8)))
    if st.button("Run scenario"):
        body = {
            "store_id": int(store_id),
            "product_id": int(product_id),
            "discount": disc,
            "precpt": rain,
            "holiday_flag": int(holiday),
            "activity_flag": int(promo),
            "days": days,
        }
        r = requests.post(f"{API}/whatif", json=body, timeout=30).json()
        st.metric("demand change", f"{r['demand_change_pct']:+.1%}")
        comp = pd.DataFrame(
            {
                "baseline order-up-to": r["baseline"]["order_up_to"],
                "scenario order-up-to": r["scenario"]["order_up_to"],
                "delta": r["order_delta"],
            },
            index=r["baseline"]["dates"],
        )
        st.bar_chart(comp[["baseline order-up-to", "scenario order-up-to"]])
        st.dataframe(comp.style.format("{:.2f}"), use_container_width=True)

with tab_drift:
    try:
        d = get("/drift")
    except requests.HTTPError:
        st.info("No drift report yet")
        st.stop()
    for a in d["alerts"] or ["No alerts"]:
        (st.warning if d["alerts"] else st.success)(a)
    st.subheader("Input drift (PSI vs previous 4 weeks)")
    st.dataframe(pd.DataFrame(d["inputs"]).T, use_container_width=True)
    if "bias_by_segment" in d:
        st.subheader("Forecast bias by city (fully-stocked days)")
        st.bar_chart(pd.DataFrame(d["bias_by_segment"]["city_id"]).set_index("seg")["bias"])
