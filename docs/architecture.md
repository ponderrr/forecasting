# M5 Forecasting System Architecture

## Overview

The M5 Forecasting System is designed to predict weekly sales direction with high accuracy
using a multi-layer ensemble approach combined with cutting-edge research techniques.

## Pipeline Stages

### 1. Data Preprocessing (`preprocessing.py`)
- Loads raw M5 data (sales, calendar, prices)
- Handles missing values and data types
- Creates product-level time series

### 2. Weekly Aggregation (`weekly_pipeline.py`)
- Aggregates daily sales to weekly totals
- Dramatically improves signal-to-noise ratio
- Reduces intermittent demand issues

### 3. Feature Engineering (`features.py`)
- **Lag Features**: 1-52 week lags
- **Rolling Statistics**: Mean, std, min, max over various windows
- **Noise Structure Features**: Volatility, zero-frequency
- **Drift Features**: Mean shift detection, drift magnitude
- **Selective Learning Weights**: Sample quality indicators

### 4. Model Training (`models.py`)
Three gradient boosting models trained with GPU acceleration:
- **LightGBM**: Fast, handles sparse data well
- **XGBoost**: GPU tree method for speed
- **CatBoost**: Handles categorical features natively

### 5. Multi-layer Stacking (`ensemble.py`)
- Ridge regression meta-learner
- Context features: model disagreement, mean prediction
- Volume-tier specific learners for heterogeneous products

### 6. Conformal Prediction (`conformal.py`)
- Uncertainty quantification without distributional assumptions
- 80% and 95% prediction intervals
- Calibrated on holdout data

## Research Techniques

### Selective Learning
From "Selective Learning for Deep TS Forecasting" (Oct 2025)
- Identifies and downweights noisy/anomalous training samples
- Helps models focus on meaningful patterns

### Structured Noise Modeling
From "Structured Noise Modeling for Enhanced TS" (Nov 2025)
- Captures volatility patterns as features
- Models heteroscedasticity in sales data

### Concept Drift Detection
From "Tackling TS Generalization via Drift" (Oct 2025)
- Detects regime changes in sales patterns
- Provides features indicating pattern stability

### Multi-layer Stacking
From "Multi-layer Stack Ensembles for TS" (Nov 2025)
- Context-aware meta-learner
- Uses model disagreement as uncertainty signal

