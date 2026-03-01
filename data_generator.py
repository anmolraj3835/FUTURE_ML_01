import pandas as pd
import numpy as np
import os

def generate_sales_data(file_path="data/raw_sales.csv"):
    np.random.seed(42)
    # Generate daily dates for 3 years
    date_rng = pd.date_range(start='2021-01-01', end='2023-12-31', freq='D')
    
    # Base sales value
    base_sales = 500
    
    # Trend: slightly increasing over time
    trend = np.linspace(0, 300, len(date_rng))
    
    # Seasonality: Weekly pattern (weekends have higher sales)
    weekly_seasonality = np.where(date_rng.weekday >= 5, 150, 0)
    
    # Seasonality: Yearly pattern (higher sales in summer and end of year)
    yearly_seasonality = 100 * np.sin(2 * np.pi * date_rng.dayofyear / 365.25) + 150 * np.exp(-((date_rng.month - 12)**2)/2)
    
    # Noise
    noise = np.random.normal(0, 50, len(date_rng))
    
    sales = base_sales + trend + weekly_seasonality + yearly_seasonality + noise
    sales = np.maximum(sales, 0) # No negative sales
    
    df = pd.DataFrame({'Date': date_rng, 'Sales': sales})
    
    # Introduce missing values (about 5%)
    missing_indices = np.random.choice(df.index, size=int(len(df) * 0.05), replace=False)
    df.loc[missing_indices, 'Sales'] = np.nan
    
    # Introduce outliers (about 1%)
    outlier_indices = np.random.choice(df.index, size=int(len(df) * 0.01), replace=False)
    df.loc[outlier_indices, 'Sales'] = df.loc[outlier_indices, 'Sales'] * np.random.uniform(2, 4, len(outlier_indices))
    
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f"Data successfully generated at {file_path}")

if __name__ == "__main__":
    generate_sales_data()
