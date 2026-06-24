import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "DATA" / "Auto_Sales_data.csv"

df = pd.read_csv(DATA_PATH)
df["ORDERDATE"] = pd.to_datetime(df["ORDERDATE"], dayfirst=True)
df = df[["ORDERDATE", "PRODUCTCODE", "QUANTITYORDERED"]].dropna()

def load_data():
    return df

def get_series(code):
    s = df[df["PRODUCTCODE"] == code].groupby(
        pd.Grouper(key="ORDERDATE", freq="ME")
    )["QUANTITYORDERED"].sum().reset_index()
    s.columns = ["date", "quantity"]
    return s

def add_features(s):
    s = s.copy()
    s["month"] = s["date"].dt.month
    s["lag_1"] = s["quantity"].shift(1)
    s["lag_3"] = s["quantity"].shift(3)
    s["lag_6"] = s["quantity"].shift(6)
    s["roll_3"] = s["quantity"].shift(1).rolling(3).mean()
    s["roll_6"] = s["quantity"].shift(1).rolling(6).mean()
    return s.dropna()

def forecast(code, horizon=3):
    s = get_series(code)
    data = add_features(s)

    cols = ["month", "lag_1", "lag_3", "lag_6", "roll_3", "roll_6"]
    X = data[cols]
    y = data["quantity"]

    model = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X, y)

    hist = s[["date", "quantity"]].copy().reset_index(drop=True)
    preds = []

    for _ in range(horizon):
        next_date = hist["date"].iloc[-1] + pd.DateOffset(months=1)
        row = pd.DataFrame([{
            "month": next_date.month,
            "lag_1": hist["quantity"].iloc[-1],
            "lag_3": hist["quantity"].iloc[-3],
            "lag_6": hist["quantity"].iloc[-6],
            "roll_3": hist["quantity"].iloc[-3:].mean(),
            "roll_6": hist["quantity"].iloc[-6:].mean(),
        }])
        p = max(float(model.predict(row)[0]), 0)
        preds.append(round(p, 2))
        hist = pd.concat([hist, pd.DataFrame({"date": [next_date], "quantity": [p]})], ignore_index=True)

    return preds

def evaluate(code):
    s = get_series(code)
    data = add_features(s)

    cols = ["month", "lag_1", "lag_3", "lag_6", "roll_3", "roll_6"]
    X = data[cols]
    y = data["quantity"]
    split = len(data) - 3

    model = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X.iloc[:split], y.iloc[:split])

    preds = model.predict(X.iloc[split:])
    mae = mean_absolute_error(y.iloc[split:], preds)
    print(f"MAE on last 3 months: {mae:.2f}")

if __name__ == "__main__":
    code = "S18_3232"
    print(f"Forecasting next 3 months for {code}")
    print("Predicted quantities:", forecast(code))
    print()
    evaluate(code)