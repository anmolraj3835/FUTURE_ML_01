# 📈 Sales & Demand Forecasting System

## Objective
A complete end-to-end Sales & Demand Forecasting system that predicts future sales using historical business data. The solution includes data preprocessing, time-series feature engineering, model building, evaluation, visualization, and business interpretation.

## 📂 Project Structure
- `data_generator.py`: Generates the simulated historical sales data.
- `src/`: Modular code for preprocessing, EDA, modeling, and evaluation.
  - `data_preprocessing.py`: Handles missing values, outliers, and time-based feature engineering.
  - `models.py`: Sets up linear regression, random forest, and SARIMA forecasting models.
  - `evaluation.py`: Computes MAE, RMSE, MAPE, and calculates residuals.
- `app.py`: The Streamlit dashboard putting everything together.
- `requirements.txt`: Python dependencies.

## 🚀 How to Run the Application
1. **Install Dependencies:**
   Ensure you have Python 3.8+ installed. Install the necessary packages via:
   ```bash
   pip install -r requirements.txt
   ```
2. **Generate Historical Data:**
   Run the data generation script to synthesize 3 years of daily sales data with realistic constraints (missing values, seasonal patterns, trend, etc.).
   ```bash
   python data_generator.py
   ```
3. **Launch the Dashboard:**
   Start the interactive Streamlit application.
   ```bash
   streamlit run app.py
   ```

## 📊 Deliverables & Features
- **Data Handling:** Imputation, IQR outlier handling, lag features, moving averages.
- **EDA Visuals:** Interactive distributions, trendlines, seasonality check.
- **Model Training:** Random Forest (for robust non-linear features) & SARIMA (time series).
- **Business Interpretation:** Extracting critical inventory suggestions based on demand confidence intervals.
