import pandas as pd
import numpy as np

def load_data(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    return df

def handle_missing_and_outliers(df):
    df = df.copy()
    
    # Missing values handling: linear interpolation
    df['Sales'] = df['Sales'].interpolate(method='linear')
    
    # Outlier detection and treatment (using IQR method)
    Q1 = df['Sales'].quantile(0.25)
    Q3 = df['Sales'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Cap outliers
    df['Sales'] = np.where(df['Sales'] > upper_bound, upper_bound, df['Sales'])
    df['Sales'] = np.where(df['Sales'] < lower_bound, lower_bound, df['Sales'])
    
    return df

def create_time_features(df):
    df = df.copy()
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Quarter'] = df['Date'].dt.quarter
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Is_Weekend'] = np.where(df['DayOfWeek'] >= 5, 1, 0)
    
    # Lag features
    df['Lag_1'] = df['Sales'].shift(1)
    df['Lag_7'] = df['Sales'].shift(7)
    df['Lag_30'] = df['Sales'].shift(30)
    
    # Rolling averages
    df['Rolling_Mean_7'] = df['Sales'].rolling(window=7).mean()
    df['Rolling_Mean_30'] = df['Sales'].rolling(window=30).mean()
    
    df = df.dropna().reset_index(drop=True)
    
    return df

def prepare_data(filepath):
    df = load_data(filepath)
    df = handle_missing_and_outliers(df)
    df = create_time_features(df)
    return df
