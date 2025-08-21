# Stock Trend Prediction (Streamlit)

A simple Streamlit app that predicts the **next-day closing price** and a **trend signal (UP/DOWN/FLAT)** from historical market data using a Random Forest model.

## Features
- Fetches historical data via **Yahoo Finance (yfinance)**
- Feature engineering (lags, SMAs, daily returns)
- Train/test split by date window
- Metrics: **MAE**, **RMSE**
- Plotly charts for price and predictions
- Next‑day forecast with basic trend signal

## Quickstart
```bash
# 1) Create & activate a virtual environment (optional but recommended)
python3 -m venv .venv
source .venv/bin/activate  # on macOS/Linux

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the app (note the quotes due to spaces in filename)
streamlit run "Stock Trend Prediction.py"
```

## Project Structure (example)
```
Stock-Trend-Prediction/
├── Stock Trend Prediction.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Notes
- This is for **educational purposes only** and not financial advice.
- If you rename the file/folder to avoid spaces, remember to update the run command.
