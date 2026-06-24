import streamlit as st
import pandas as pd
import plotly.graph_objects as go


from src.forecasting import (
    load_data,
    get_series,
    forecast,
    evaluate
)

st.set_page_config(
    page_title="Auto Parts Sales Forecasting",
    layout="wide"
)

st.title("Auto Parts Sales Forecasting")

df = load_data()

product_codes = sorted(
    df["PRODUCTCODE"].unique()
)

selected_code = st.selectbox(
    "Select Product Code",
    product_codes
)

horizon = st.slider(
    "Forecast Horizon (Months)",
    min_value=1,
    max_value=12,
    value=3
)

if st.button("Generate Forecast"):

    series = get_series(selected_code)

    predictions = forecast(
        selected_code,
        horizon=horizon
    )

    st.subheader("Forecast")

    forecast_dates = pd.date_range(
        start=series["date"].max() + pd.DateOffset(months=1),
        periods=horizon,
        freq="ME"
    )

    forecast_df = pd.DataFrame({
        "Date": forecast_dates,
        "Predicted Quantity": predictions
    })

    st.dataframe(
        forecast_df,
        use_container_width=True
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=series["date"],
            y=series["quantity"],
            mode="lines+markers",
            name="Historical"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=predictions,
            mode="lines+markers",
            name="Forecast"
        )
    )

    fig.update_layout(
        title=f"Demand Forecast for {selected_code}",
        xaxis_title="Date",
        yaxis_title="Quantity Ordered"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Model Evaluation")

    try:
        evaluate(selected_code)
    except:
        pass

    data = get_series(selected_code)

    from src.forecasting import (
        add_features,
        XGBRegressor,
        mean_absolute_error
    )

    features = add_features(data)

    cols = [
        "month",
        "lag_1",
        "lag_3",
        "lag_6",
        "roll_3",
        "roll_6"
    ]

    split = len(features) - 3

    model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=42
    )

    model.fit(
        features[cols].iloc[:split],
        features["quantity"].iloc[:split]
    )

    preds = model.predict(
        features[cols].iloc[split:]
    )

    mae = mean_absolute_error(
        features["quantity"].iloc[split:],
        preds
    )

    st.metric(
        "MAE",
        f"{mae:.2f}"
    )

    csv = forecast_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Forecast CSV",
        csv,
        file_name=f"{selected_code}_forecast.csv",
        mime="text/csv"
    )
