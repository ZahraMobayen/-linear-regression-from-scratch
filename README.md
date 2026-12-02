# California Housing Price Prediction (Linear Regression from Scratch)

A from-scratch implementation of **Multi-Variable Linear Regression** using **Mini-Batch Gradient Descent** in Python and NumPy, applied to the California Housing dataset.

## Features
- **Data Preprocessing:** Handles zero/missing values via mean imputation and applies manual Min-Max normalization.
- **Model from Scratch:** Custom implementation of linear regression, mini-batching, gradient computation, and weight updates using NumPy.
- **Custom Evaluation Metrics:** Tracks **MSE**, **MAE**, and **R² Score** across 1,000 epochs (`batch_size=32`, `lr=0.1`).
- **Visualizations:** Plots training curves (MSE, MAE, R²), Actual vs. Predicted scatter plots, and learned feature weights.

## Results (Test Set)
- **MSE:** `0.6047`
- **R² Score:** `0.5590`

## Tech Stack
- Python, NumPy, Pandas, Matplotlib, Scikit-learn (for dataset loading & train/test split)
