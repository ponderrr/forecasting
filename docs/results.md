# M5 Forecasting Results

## Summary

| Metric | Value |
|--------|-------|
| Mean Directional Accuracy | 94.69% |
| Median Directional Accuracy | 100.00% |
| Products > 90% Accuracy | 349/500 (70%) |
| Products > 80% Accuracy | 471/500 (94%) |

## Improvement Journey

1. **Daily Baseline**: 66% directional accuracy
   - High noise from intermittent demand
   - Many zero-sale days make direction prediction difficult

2. **Daily + Hyperparameter Optimization**: 66.1%
   - Extensive Optuna hyperparameter search
   - Marginal improvement - hit a ceiling

3. **Weekly Aggregation**: ~85%
   - Aggregating daily to weekly dramatically improved signal
   - Clearer patterns emerge

4. **Weekly + Research Techniques**: 94.69%
   - Selective learning, noise modeling, drift detection
   - Multi-layer stacking ensemble
   - Final production system

## Model Contributions

The Ridge meta-learner learned these weights:
- **LightGBM**: 0.60 (strongest contributor)
- **XGBoost**: 0.59 (close second)
- **CatBoost**: -0.39 (acts as regularizer)

The negative CatBoost weight suggests it provides complementary
information that helps when other models are overconfident.

## Prediction Intervals

Using conformal prediction:
- 80% intervals: Calibrated coverage of ~80%
- 95% intervals: Calibrated coverage of ~95%

## Visualizations

See `outputs/weekly/visualizations/` for:
- `summary_card.png`: Overall results summary
- `dir_accuracy_distribution.png`: Accuracy distribution
- `sample_forecasts.png`: Example forecasts with intervals
- `rmse_vs_accuracy.png`: Error vs accuracy scatter

