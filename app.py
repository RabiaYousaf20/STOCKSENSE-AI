import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

from datetime import date

from stock_prediction import (
    fetch_stock_data,
    calculate_kpis,
    train_model
)


# ---------------------------------------------------
# Page Config
# ---------------------------------------------------
st.set_page_config(
    page_title="StockSense AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------
# Custom CSS
# ---------------------------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0d1117;
    color: #e6edf3;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------
# Plot Theme
# ---------------------------------------------------
PLOT_LAYOUT = dict(
    paper_bgcolor="#0d1117",
    plot_bgcolor="#0d1117",
    font=dict(color="#e6edf3"),
)


# ---------------------------------------------------
# Popular Stocks
# ---------------------------------------------------
POPULAR = {
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "Tesla (TSLA)": "TSLA",
    "NVIDIA (NVDA)": "NVDA",
}


# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------
with st.sidebar:

    st.title("⚙️ Configuration")

    quick = st.selectbox(
        "Popular Stocks",
        ["— select —"] + list(POPULAR.keys())
    )

    ticker_input = st.text_input(
        "Ticker",
        value="" if quick == "— select —" else POPULAR[quick]
    )

    start_date = st.date_input(
        "Start Date",
        value=date(2022, 1, 1)
    )

    end_date = st.date_input(
        "End Date",
        value=date.today()
    )

    test_size = st.slider(
        "Test Size %",
        10,
        40,
        20
    ) / 100

    features = st.multiselect(
        "Features",
        ["Open", "High", "Low", "Volume"],
        default=["Open", "High", "Low", "Volume"]
    )

    run = st.button("🚀 Run Prediction")


# ---------------------------------------------------
# Hero
# ---------------------------------------------------
st.title("📈 StockSense AI")

st.write(
    "Historical stock analysis and prediction using Linear Regression"
)


# ---------------------------------------------------
# Validation
# ---------------------------------------------------
ticker = ticker_input.strip().upper()

if not run:

    st.info("Configure options and click Run Prediction.")

    st.stop()

if not ticker:

    st.warning("Enter ticker symbol.")

    st.stop()

if not features:

    st.warning("Select at least one feature.")

    st.stop()


# ---------------------------------------------------
# Fetch Data
# ---------------------------------------------------
with st.spinner("Fetching stock data..."):

    data = fetch_stock_data(
        ticker,
        start_date,
        end_date
    )

    if data is None:

        st.error("No data found.")

        st.stop()


# ---------------------------------------------------
# KPIs
# ---------------------------------------------------
kpis = calculate_kpis(data)

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric(
    "Latest Close",
    f"${kpis['latest']:.2f}",
    f"{kpis['delta']:+.2f} ({kpis['pct']:+.2f}%)"
)

k2.metric(
    "52 Week High",
    f"${kpis['high52']:.2f}"
)

k3.metric(
    "52 Week Low",
    f"${kpis['low52']:.2f}"
)

k4.metric(
    "Avg Volume",
    f"{kpis['avg_vol']/1e6:.2f}M"
)

k5.metric(
    "Data Points",
    f"{len(data):,}"
)


# ---------------------------------------------------
# Tabs
# ---------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "Charts",
    "Data",
    "Prediction"
])


# ---------------------------------------------------
# Charts Tab
# ---------------------------------------------------
with tab1:

    st.subheader("Closing Price")

    fig1 = go.Figure()

    fig1.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Close"],
            mode="lines",
            name="Close"
        )
    )

    fig1.update_layout(
        **PLOT_LAYOUT,
        height=400
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )


# ---------------------------------------------------
# Data Tab
# ---------------------------------------------------
with tab2:

    st.subheader("Raw Data")

    st.dataframe(data.tail(20))

    st.subheader("Statistics")

    st.dataframe(data.describe())


# ---------------------------------------------------
# Prediction Tab
# ---------------------------------------------------
with tab3:

    results = train_model(
        data,
        features,
        test_size
    )

    preds = results["preds"]

    y_test = results["y_test"]

    model = results["model"]

    r2 = results["r2"]

    mae = results["mae"]

    rmse = results["rmse"]

    mape = results["mape"]


    # Metrics
    m1, m2, m3, m4 = st.columns(4)

    m1.metric("R²", f"{r2:.4f}")

    m2.metric("MAE", f"{mae:.2f}")

    m3.metric("RMSE", f"{rmse:.2f}")

    m4.metric("MAPE", f"{mape:.2f}%")


    # Actual vs Predicted
    st.subheader("Actual vs Predicted")

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            y=y_test.values.flatten(),
            mode="lines",
            name="Actual"
        )
    )

    fig2.add_trace(
        go.Scatter(
            y=preds,
            mode="lines",
            name="Predicted"
        )
    )

    fig2.update_layout(
        **PLOT_LAYOUT,
        height=400
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )


    # Coefficients
    st.subheader("Feature Coefficients")

    coef_df = pd.DataFrame({
        "Feature": features,
        "Coefficient": model.coef_
    })

    st.dataframe(coef_df)