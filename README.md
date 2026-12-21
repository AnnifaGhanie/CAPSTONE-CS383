This is my NYC NO₂ Air Quality Prediction Capstone

# NYC NO₂ Air Quality Prediction Capstone

Predicting neighborhood-level Nitrogen Dioxide (NO₂) concentrations in parts per billion (ppb) across New York City using geographic levels, seasonal measurement periods, and year.

## Live Demo
- **Interactive App:** [Launch Streamlit App]([https://your-app-name.streamlit.app](https://capstone-cs383-ghanie-annifa.streamlit.app/))

## Overview
Nitrogen dioxide (NO₂) is a key urban air quality indicator associated with traffic and seasonal heating patterns. Built as a CS 383 Data Science capstone project, this end-to-end machine learning pipeline explores NYC air quality data and evaluates how well neighborhood location, season, and year predict NO₂ concentrations (ppb).

### What This Project Covers
- **Exploratory Data Analysis:** Examined distributions, skewness, and seasonal/geographic trends across NYC neighborhoods.
- **Preprocessing & Leakage Prevention:** Split data using an 80/20 train/test split and applied `StandardScaler` and `OneHotEncoder` inside a structured pipeline so test data never leaked into training.
- **Modeling & Evaluation:** Compared a baseline model against Linear Regression, Random Forest, and Gradient Boosting using 5-fold cross-validation, ablation checks, MAE, RMSE, $R^2$, and residual diagnostics.
- **Communication & Responsible Use:** Documented model behavior, assumptions, and limitations in a Model Card and deployed an interactive dashboard for exploring predictions.

## Tech Stack
- **Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** scikit-learn (`ColumnTransformer`, `Pipeline`, `StandardScaler`, `OneHotEncoder`, Linear Regression, Random Forest, Gradient Boosting, `KFold` cross-validation)
- **Visualization & Deployment:** Matplotlib / Seaborn, Streamlit (`streamlit.app`)
- **Tools:** VS Code, Git, GitHub

## Features Used
- **Geographic Level:** `CD`, `UHF42`, `UHF34`, and `Borough`
- **Temporal:** Seasonal measurement period and year
- **Target:** Neighborhood-level NO₂ concentration (`ppb`)

## Running Locally
```bash
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name
pip install -r requirements.txt
streamlit run app.py

Predictions rely on geographic level, season, and year; adding richer exogenous features (such as traffic volume, weather data, or proximity to highways and industrial zones) could help capture finer neighborhood-level variance.
