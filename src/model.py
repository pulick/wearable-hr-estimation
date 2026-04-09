import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import os


def load_data(features_path: str, labels_path: str):
    X = pd.read_csv(features_path)
    y = np.load(labels_path)
    return X, y


def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    return train_test_split(X, y, 
                            test_size=test_size, 
                            random_state=random_state)


def evaluate(name: str, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    print(f"{name:20s} → RMSE: {rmse:.2f} BPM  |  MAE: {mae:.2f} BPM")
    return {'model': name, 'rmse': rmse, 'mae': mae}


def train_all_models(X_train, X_test, y_train, y_test):
    results = []

    # scale for linear regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # 1 — Linear Regression (baseline)
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    results.append(evaluate("LinearRegression", y_test, y_pred_lr))

    # 2 — Random Forest
    rf = RandomForestRegressor(n_estimators=100, 
                                random_state=42, 
                                n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    results.append(evaluate("RandomForest", y_test, y_pred_rf))

    # 3 — XGBoost
    xgb = XGBRegressor(n_estimators=200,
                        learning_rate=0.05,

                        max_depth=6,
                        random_state=42,
                        n_jobs=-1,
                        verbosity=0)
    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict(X_test)
    results.append(evaluate("XGBoost", y_test, y_pred_xgb))

    # save best model
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(xgb, os.path.join(models_dir, 'xgboost_model.pkl'))
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))
    print("\nXGBoost model saved to models/ ✅")
    return results, y_pred_lr, y_pred_rf, y_pred_xgb, y_test

