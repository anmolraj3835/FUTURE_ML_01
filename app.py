import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_preprocessing import load_data, handle_missing_and_outliers, create_time_features
from src.models import prepare_train_test, get_features_target, train_linear_regression, train_random_forest, train_sarima, forecast_sarima
from src.evaluation import evaluate_model, calculate_residuals
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Sales & Demand Forecasting", layout="wide")

st.title("📈 Sales & Demand Forecasting System")
st.markdown("An end-to-end system for predicting future sales and extracting business insights.")

# --- NAVIGATION ---
menu = ["Data Overview", "Exploratory Data Analysis", "Model Evaluation", "Forecasting & Insights"]
choice = st.sidebar.selectbox("Navigation", menu)

# --- LOAD DATA ---
@st.cache_data
def get_processed_data():
    raw_df = load_data("data/raw_sales.csv")
    cleaned_df = handle_missing_and_outliers(raw_df)
    final_df = create_time_features(cleaned_df)
    return raw_df, cleaned_df, final_df

raw_df, cleaned_df, df = get_processed_data()

if choice == "Data Overview":
    st.header("1️⃣ Data Handling & Preparation")
    
    st.subheader("Raw Data Preview")
    st.dataframe(raw_df.head(), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Missing Values (Simulated)**")
        st.write(raw_df.isnull().sum())
    with col2:
        st.write("**Data After Cleaning & Imputation**")
        st.write(cleaned_df.isnull().sum())
        
    st.subheader("Final Featured Data")
    st.markdown("We added time-based features: Year, Month, Week, Lag Features, and Rolling Averages.")
    st.dataframe(df.head(), use_container_width=True)

elif choice == "Exploratory Data Analysis":
    st.header("2️⃣ Exploratory Data Analysis (EDA)")
    
    st.subheader("Time Series Trend Analysis")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df['Date'], df['Sales'], label='Daily Sales', color='blue', alpha=0.6)
    ax.plot(df['Date'], df['Rolling_Mean_30'], label='30-Day Rolling Mean', color='red')
    ax.set_title("Sales Over Time with Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    st.pyplot(fig)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Monthly Seasonality")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(x='Month', y='Sales', data=df, ax=ax, palette="viridis")
        ax.set_title("Sales Distribution by Month")
        st.pyplot(fig)
        
    with col2:
        st.subheader("Weekly Seasonality")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(x='DayOfWeek', y='Sales', data=df, ax=ax, palette="magma")
        ax.set_title("Sales Distribution by Day of Week (0=Mon, 6=Sun)")
        st.pyplot(fig)
        
    st.subheader("Sales Distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(df['Sales'], bins=30, kde=True, ax=ax, color='purple')
    ax.set_title("Distribution of Sales")
    st.pyplot(fig)

elif choice == "Model Evaluation":
    st.header("3️⃣ Model Development & Evaluation")
    
    train, test = prepare_train_test(df, train_ratio=0.8)
    X_train, y_train = get_features_target(train)
    X_test, y_test = get_features_target(test)
    
    st.write(f"**Training Set Size:** {len(train)} | **Test Set Size:** {len(test)}")
    
    with st.spinner("Training Models..."):
        # Linear Regression
        lr_model = train_linear_regression(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        
        # Random Forest
        rf_model = train_random_forest(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        
        # SARIMA
        st.info("Training SARIMA (This might take a moment...)")
        # Train SARIMA just on the target series for simplicity (univariate)
        train_series = train.set_index('Date')['Sales']
        sarima_res = train_sarima(train_series, order=(1,1,1), seasonal_order=(1,1,1,7))
        sarima_pred, _ = forecast_sarima(sarima_res, steps=len(test))
        
    st.subheader("Performance Comparison")
    
    res_lr = evaluate_model(y_test, lr_pred)
    res_rf = evaluate_model(y_test, rf_pred)
    res_sarima = evaluate_model(y_test, sarima_pred.values)
    
    eval_df = pd.DataFrame([res_lr, res_rf, res_sarima], index=['Linear Regression', 'Random Forest', 'SARIMA'])
    st.table(eval_df.style.highlight_min(axis=0, color='lightgreen'))
    
    st.subheader("Actual vs Predicted (Test Set)")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(test['Date'], y_test.values, label='Actual', color='black', linewidth=2)
    ax.plot(test['Date'], rf_pred, label='Random Forest', linestyle='--', color='orange')
    ax.plot(test['Date'], sarima_pred.values, label='SARIMA', linestyle='-.', color='blue')
    ax.set_title("Forecast Comparison on Test Data")
    ax.legend()
    st.pyplot(fig)
    
    st.subheader("Residual Analysis (Random Forest)")
    residuals = calculate_residuals(y_test, rf_pred)
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.scatterplot(x=rf_pred, y=residuals, ax=ax, alpha=0.6, color='red')
    ax.axhline(0, color='black', linestyle='--')
    ax.set_title("Residuals vs Predicted")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residuals")
    st.pyplot(fig)

elif choice == "Forecasting & Insights":
    st.header("4️⃣ Forecasting Output & Business Insights")
    
    forecast_days = st.slider("Select Forecast Horizon (Days)", min_value=30, max_value=180, value=90, step=30)
    
    with st.spinner("Generating Forecast..."):
        # Train SARIMA on FULL data
        full_series = df.set_index('Date')['Sales']
        sarima_full = train_sarima(full_series, order=(1,1,1), seasonal_order=(1,1,1,7))
        pred_mean, conf_int = forecast_sarima(sarima_full, steps=forecast_days)
        
        last_date = df['Date'].max()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq='D')
    
    st.subheader(f"Sales Forecast for Next {forecast_days} Days")
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot recent history (last 180 days for better view)
    recent_df = df.tail(180)
    ax.plot(recent_df['Date'], recent_df['Sales'], label='Historical Actuals', color='black')
    
    # Plot forecast
    ax.plot(future_dates, pred_mean, label='Forecast', color='blue', linestyle='--')
    ax.fill_between(future_dates, conf_int.iloc[:, 0], conf_int.iloc[:, 1], color='blue', alpha=0.2, label='Confidence Interval')
    
    ax.set_title("Future Demand Forecasting")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales Volume")
    ax.legend()
    st.pyplot(fig)
    
    st.header("5️⃣ Business Interpretation")
    
    st.markdown("""
    ### 📌 Key Insights & Actionable Recommendations
    
    **1. Peak Demand Periods:**
    * Historical data and forecasts show consistent peaks during weekends and towards the end of the year.
    * **Action:** Scale up inventory and staff levels on Thursdays and Fridays to prepare for the weekend rush. Increase marketing spends in Q4.
    
    **2. Low-Sales Months:**
    * Mid-year periods typically experience a slight dip in sales volume.
    * **Action:** Introduce targeted promotions or discounts during off-peak seasons to stimulate demand.
    
    **3. Growth Trend:**
    * The overall 3-year trend is upward, indicating healthy business expansion.
    * **Action:** Invest in long-term capacity building (e.g., larger warehouse space or more permanent staff) to support sustained growth.
    
    **4. Inventory Planning:**
    * The forecast provides a baseline with confidence intervals.
    * **Action:** Use the *lower bound* of the confidence interval for essential/perishable items to avoid waste, and target the *upper bound* for non-perishable high-margin items to prevent stockouts.
    
    **5. Risk Patterns:**
    * Anomalies and abrupt drops can occur (as modeled by our data cleaning). Always buffer about 5-10% of safety stock to absorb unpredicted supply chain shocks.
    """)
