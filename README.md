# Auto Sales Forecasting

This project is a small Streamlit app that forecasts monthly auto parts sales for a selected product code.

It uses the `DATA/Auto_Sales_data.csv` dataset and the columns `ORDERDATE`, `PRODUCTCODE`, and `QUANTITYORDERED`.

The model used is XGBoost.

## How to run

Install the requirements, then run:

```bash
streamlit run app.py
```