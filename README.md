# Heart Rate Estimation from Wrist PPG Using XGBoost

Predicting heart rate from noisy wrist wearable sensor data 
using machine learning regression.

## Problem
Wrist PPG signals are corrupted by motion artifacts during 
physical activity. This project builds a regression pipeline 
to accurately estimate heart rate from noisy wearable data.

## Dataset
WESAD — 15 subjects wearing wrist PPG + accelerometer
Ground truth: ECG-derived heart rate

## Results
| Model | RMSE | MAE |
|---|---|---|
| Linear Regression | 10.99 BPM | 7.65 BPM |
| Random Forest | 7.91 BPM | 4.63 BPM |
| **XGBoost** | **7.61 BPM** | **4.67 BPM** |

## Stack
Python · scikit-learn · XGBoost · scipy · neurokit2

## Pipeline
1. Bandpass filter BVP signal (0.5–4.0 Hz)
2. Resample + align ACC to 64Hz
3. Sliding window (8s windows, 2s step)
4. Extract 18 time + frequency domain features
5. Train XGBoost regression model
6. Evaluate with RMSE, MAE, Bland-Altman plot