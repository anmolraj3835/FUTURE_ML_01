import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')

def prepare_train_test(df, target_col='Sales', date_col='Date', train_ratio=0.8):
    df_sorted = df.sort_values(by=date_col)
    train_size = int(len(df_sorted) * train_ratio)
    
    train = df_sorted.iloc[:train_size].copy()
    test = df_sorted.iloc[train_size:].copy()
    
    return train, test

def get_features_target(df, target_col='Sales', drop_cols=['Date', 'Sales']):
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).fillna(0)
    y = df[target_col]
    return X, y

def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, random_state=42):
    model = RandomForestRegressor(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def train_sarima(train_series, order=(1,1,1), seasonal_order=(1,1,1,7)):
    model = SARIMAX(train_series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    results = model.fit(disp=False)
    return results

def forecast_sarima(model_results, steps):
    forecast = model_results.get_forecast(steps=steps)
    return forecast.predicted_mean, forecast.conf_int()
