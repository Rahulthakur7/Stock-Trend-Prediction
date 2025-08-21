
# Stocks Trend Prediction 


import warnings
warnings.filterwarnings("ignore")

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Streamlit Page Config
st.set_page_config(
    page_title="Stocks Trend Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stocks Trend Prediction")
st.caption("A simple, educational app that uses historical prices to predict next-day Close and a basic trend signal (UP/DOWN/FLAT).")

# Sidebar Inputs
with st.sidebar:
    st.header("⚙️ Settings")
    ticker = st.text_input("Ticker (Yahoo Finance symbol)", value="AAPL").strip().upper()

    today = date.today()
    default_start = today - timedelta(days=365 * 5)

    start_date = st.date_input("Start date", value=default_start, min_value=date(1990, 1, 1), max_value=today - timedelta(days=7))
    end_date = st.date_input("End date", value=today, min_value=start_date + timedelta(days=30), max_value=today)

    lags = st.slider("Number of lag days (features)", min_value=1, max_value=15, value=5)
    test_size_days = st.slider("Test window (days)", min_value=30, max_value=365, value=120, step=10)
    n_estimators = st.slider("RandomForest trees", min_value=100, max_value=1000, value=400, step=50)
    flat_band_bps = st.slider("Flat band (basis points)", min_value=0, max_value=100, value=10, step=5)


# Data Loading
@st.cache_data(show_spinner=True)
def load_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    df = yf.download(ticker, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(), progress=False, auto_adjust=True)
    df.index = pd.to_datetime(df.index)
    return df

if not ticker:
    st.warning("Please enter a ticker symbol (e.g., AAPL, MSFT, TSLA).")
    st.stop()

df = load_prices(ticker, start_date, end_date)

if df.empty or len(df) < 60:
    st.error("Not enough data. Try expanding the date range or using a different ticker.")
    st.stop()

st.subheader(f"Price Chart: {ticker}")
fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name="OHLC"
))
fig.update_layout(height=420, xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig, use_container_width=True)


# Feature Engineering
@st.cache_data(show_spinner=False)
def make_features(data: pd.DataFrame, lags: int) -> pd.DataFrame:
    X = data.copy()
    X["Return_1d"] = X["Close"].pct_change()
    for win in [5, 10, 20]:
        X[f"SMA_{win}"] = X["Close"].rolling(win).mean()
    for i in range(1, lags + 1):
        X[f"Close_lag{i}"] = X["Close"].shift(i)
    X["Target_Close_t+1"] = X["Close"].shift(-1)
    X = X.dropna().copy()
    return X

X = make_features(df, lags)
feature_cols = [c for c in X.columns if c not in ["Target_Close_t+1"]]
target_col = "Target_Close_t+1"

if test_size_days >= len(X):
    st.error("Test window is larger than available data.")
    st.stop()

test_start_date = X.index.max() - timedelta(days=test_size_days)
train = X[X.index < test_start_date]
test = X[X.index >= test_start_date]

X_train, y_train = train[feature_cols], train[target_col]
X_test, y_test = test[feature_cols], test[target_col]


# Model
rf = Pipeline(steps=[
    ("scaler", StandardScaler(with_mean=False)),
    ("rf", RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1
    ))
])

rf.fit(X_train, y_train)


# Evaluation (FIXED SHAPE ISSUE)
y_pred = rf.predict(X_test)


y_test = np.array(y_test).ravel()
y_pred = np.array(y_pred).ravel()

mae = mean_absolute_error(y_test, y_pred)
rmse = math.sqrt(mean_squared_error(y_test, y_pred))

st.metric("MAE", f"{mae:.4f}")
st.metric("RMSE", f"{rmse:.4f}")

# Plot
st.subheader("Actual vs Predicted (Test Window)")
pred_df = pd.DataFrame({
    "y_test": y_test,
    "y_pred": y_pred
}, index=test.index)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=pred_df.index, y=pred_df["y_test"], mode="lines", name="Actual Close"))
fig2.add_trace(go.Scatter(x=pred_df.index, y=pred_df["y_pred"], mode="lines", name="Predicted Close"))
fig2.update_layout(height=400, xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig2, use_container_width=True)


# Next-Day Forecast 

last_row = X.iloc[[-1]]
last_close = float(df["Close"].iloc[-1])    
pred_next_close = float(rf.predict(last_row[feature_cols])[0])  
pred_move = float((pred_next_close - last_close) / last_close)  

bps = pred_move * 10000
flat_threshold = flat_band_bps / 10000.0

if abs(pred_move) <= flat_threshold:
    signal = "FLAT"
elif pred_move > 0:
    signal = "UP"
else:
    signal = "DOWN"

st.subheader("Next-Day Forecast")
st.write(f"Last Close: {last_close:.2f}")
st.write(f"Predicted Next Close: {pred_next_close:.2f}")
st.write(f"Predicted Move: {pred_move*100:.2f}%")
st.write(f"Signal: **{signal}**")

st.caption("Built with ❤️ in Streamlit. Not financial advice.")
st.caption("Zindigi ke saath bhi ,Jindigi ke baad bhi!")

