# 📈 StockSense AI

StockSense AI is a Streamlit-based stock market analysis and prediction dashboard that uses Machine Learning (Linear Regression) to analyze historical stock data and predict closing prices.

The project downloads real-time historical stock data using Yahoo Finance and provides interactive visualizations, KPIs, and prediction analysis through a modern dashboard interface.

---

# 🚀 Features

## 📊 Stock Data Analysis
- Historical stock price analysis
- Interactive charts and graphs
- OHLC candlestick chart
- Volume analysis
- Correlation heatmap

---

## 🤖 Machine Learning Prediction
- Linear Regression model
- Train/Test split customization
- Closing price prediction
- Actual vs Predicted comparison
- Residual analysis
- Feature coefficient analysis

---

## 📈 Dashboard Features
- Dark modern UI
- Interactive sidebar controls
- Multiple stock selection
- KPI cards
- Data explorer tab
- Statistical summaries

---

# 🛠 Technologies Used

## Frontend
- Streamlit
- Plotly

## Backend / Data Processing
- Python
- Pandas
- NumPy
- yFinance

## Machine Learning
- Scikit-Learn
- Linear Regression

---

# 📁 Project Structure

```bash
StockSenseAI/
│
├── app.py
├── stock_prediction.py
├── requirements.txt
└── README.md

📄 File Description
app.py

Contains:

Streamlit UI
Dashboard layout
Charts
Tabs
User inputs
Visualization logic
stock_prediction.py

Contains:

Stock data fetching
KPI calculations
Machine Learning model
Model training
Prediction logic
Evaluation metrics