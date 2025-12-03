"""Calculate metrics at each step"""
import pandas as pd

base = pd.read_csv('outputs/weekly/base_model_results.csv')
final = pd.read_csv('outputs/weekly/final_results.csv')

print('='*60)
print('METRICS AT EACH STEP')
print('='*60)

print('\n1. BASE MODELS (Before Ensemble):')
print(f'   RMSE: {base["rmse"].mean():.2f}')
print(f'   MAE: {base["mae"].mean():.2f}')
print(f'   Directional Accuracy: {base["dir_accuracy"].mean():.2f}%')

print('\n2. AFTER ENSEMBLE (Meta-Learner):')
print(f'   RMSE: {final["rmse"].mean():.2f}')
print(f'   MAE: {final["mae"].mean():.2f}')
print(f'   Directional Accuracy: {final["dir_accuracy"].mean():.2f}%')

print('\n3. IMPROVEMENT:')
rmse_improve = ((base["rmse"].mean() - final["rmse"].mean()) / base["rmse"].mean() * 100)
mae_improve = ((base["mae"].mean() - final["mae"].mean()) / base["mae"].mean() * 100)
acc_improve = final["dir_accuracy"].mean() - base["dir_accuracy"].mean()
print(f'   RMSE: {rmse_improve:.1f}% reduction')
print(f'   MAE: {mae_improve:.1f}% reduction')
print(f'   Directional Accuracy: +{acc_improve:.2f} percentage points')

print('\n4. MEDIAN VALUES:')
print(f'   Base RMSE: {base["rmse"].median():.2f}')
print(f'   Final RMSE: {final["rmse"].median():.2f}')
print(f'   Base Dir Acc: {base["dir_accuracy"].median():.2f}%')
print(f'   Final Dir Acc: {final["dir_accuracy"].median():.2f}%')

