"""
Retrain M5 models with optimized hyperparameters
Run this after hyperopt.py completes
"""
import gc
import pickle
import warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import Ridge
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import torch
import json

warnings.filterwarnings('ignore')

# Paths
PROJECT_DIR = Path('C:/Users/mrfro/forecasting')
FEATURES_DIR = PROJECT_DIR / 'data' / 'features'
MODELS_DIR = PROJECT_DIR / 'models'
SAMPLED_DIR = MODELS_DIR / 'sampled'
ENSEMBLE_DIR = MODELS_DIR / 'ensemble'
OPTUNA_DIR = PROJECT_DIR / 'optuna_results'
OUTPUTS_DIR = PROJECT_DIR / 'outputs'
METRICS_DIR = OUTPUTS_DIR / 'metrics'

# Ensure directories exist
SAMPLED_DIR.mkdir(parents=True, exist_ok=True)
ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# GPU check
GPU_AVAILABLE = torch.cuda.is_available()
print(f"GPU Available: {GPU_AVAILABLE}")


def load_features_safe():
    """Load features parquet with proper handling for dictionary columns"""
    print("Loading features...")
    
    feature_file = FEATURES_DIR / 'sampled_features_all.parquet'
    table = pq.read_table(feature_file)
    
    # Cast dictionary columns to strings
    dict_cols = ['id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    for col in dict_cols:
        if col in table.schema.names:
            idx = table.schema.get_field_index(col)
            arr = table.column(col).cast(pa.large_string())
            table = table.set_column(idx, col, arr)
    
    df = table.to_pandas()
    print(f"Loaded features: {df.shape}")
    return df


def load_best_params():
    """Load optimized parameters from Optuna results"""
    params_file = OPTUNA_DIR / 'best_params.pkl'
    
    if not params_file.exists():
        # Try JSON
        json_file = OPTUNA_DIR / 'best_params.json'
        if json_file.exists():
            with open(json_file, 'r') as f:
                return json.load(f)
        raise FileNotFoundError(f"No best params found in {OPTUNA_DIR}")
    
    with open(params_file, 'rb') as f:
        return pickle.load(f)


def get_feature_columns(df):
    """Get numeric feature column names"""
    exclude = ['series_id', 'id', 'd', 'date', 'sales', 'item_id', 'store_id', 
               'cat_id', 'dept_id', 'state_id', 'volume_tier', 'wm_yr_wk', 'day_num']
    numeric_types = ['int16', 'int32', 'int64', 'float32', 'float64']
    return [c for c in df.columns 
            if c not in exclude and df[c].dtype.name in numeric_types]


def calculate_directional_accuracy(y_true, y_pred):
    """Calculate directional accuracy"""
    if len(y_true) < 2:
        return 0.5
    true_dir = np.diff(y_true) > 0
    pred_dir = np.diff(y_pred) > 0
    return np.mean(true_dir == pred_dir) * 100  # Return as percentage


def train_product_models(df, product_id, best_params, feature_cols):
    """Train all models for a single product"""
    product_df = df[df['series_id'] == product_id].copy()
    
    # Sort by day
    if 'd' in product_df.columns:
        if product_df['d'].dtype == 'object':
            product_df['day_num'] = product_df['d'].str.extract(r'(\d+)').astype(int)
        else:
            product_df['day_num'] = product_df['d']
    elif 'day' in product_df.columns:
        product_df['day_num'] = product_df['day']
    else:
        product_df['day_num'] = range(len(product_df))
    
    product_df = product_df.sort_values('day_num')
    
    # Split: last 28 days for validation
    max_day = product_df['day_num'].max()
    train = product_df[product_df['day_num'] <= max_day - 28]
    val = product_df[product_df['day_num'] > max_day - 28]
    
    if len(train) < 50 or len(val) < 7:
        return None
    
    X_train = train[feature_cols].fillna(0).astype(np.float32)
    y_train = train['sales'].values.astype(np.float32)
    X_val = val[feature_cols].fillna(0).astype(np.float32)
    y_val = val['sales'].values.astype(np.float32)
    
    models = {}
    predictions = {}
    metrics = {}
    
    # Train LightGBM
    try:
        lgb_params = best_params.get('lightgbm', {}).copy()
        lgb_params.update({
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'n_jobs': -1,
            'device': 'cpu',
            'random_state': 42,
        })
        
        model_lgb = lgb.LGBMRegressor(**lgb_params)
        model_lgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        
        preds_lgb = np.clip(model_lgb.predict(X_val), 0, None)
        
        models['lightgbm'] = model_lgb
        predictions['lightgbm'] = preds_lgb
        metrics['lightgbm'] = {
            'rmse': np.sqrt(mean_squared_error(y_val, preds_lgb)),
            'mae': mean_absolute_error(y_val, preds_lgb),
            'dir_acc': calculate_directional_accuracy(y_val, preds_lgb)
        }
    except Exception as e:
        print(f"  LightGBM error for {product_id}: {e}")
    
    # Train XGBoost
    try:
        xgb_params = best_params.get('xgboost', {}).copy()
        xgb_params.update({
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'tree_method': 'hist',
            'device': 'cuda' if GPU_AVAILABLE else 'cpu',
            'verbosity': 0,
            'random_state': 42,
        })
        
        model_xgb = xgb.XGBRegressor(**xgb_params)
        model_xgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        preds_xgb = np.clip(model_xgb.predict(X_val), 0, None)
        
        models['xgboost'] = model_xgb
        predictions['xgboost'] = preds_xgb
        metrics['xgboost'] = {
            'rmse': np.sqrt(mean_squared_error(y_val, preds_xgb)),
            'mae': mean_absolute_error(y_val, preds_xgb),
            'dir_acc': calculate_directional_accuracy(y_val, preds_xgb)
        }
    except Exception as e:
        print(f"  XGBoost error for {product_id}: {e}")
    
    # Train CatBoost
    try:
        cb_params = best_params.get('catboost', {}).copy()
        cb_params.update({
            'loss_function': 'RMSE',
            'task_type': 'GPU' if GPU_AVAILABLE else 'CPU',
            'devices': '0',
            'verbose': False,
            'random_state': 42,
        })
        
        model_cb = CatBoostRegressor(**cb_params)
        model_cb.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        
        preds_cb = np.clip(model_cb.predict(X_val), 0, None)
        
        models['catboost'] = model_cb
        predictions['catboost'] = preds_cb
        metrics['catboost'] = {
            'rmse': np.sqrt(mean_squared_error(y_val, preds_cb)),
            'mae': mean_absolute_error(y_val, preds_cb),
            'dir_acc': calculate_directional_accuracy(y_val, preds_cb)
        }
    except Exception as e:
        print(f"  CatBoost error for {product_id}: {e}")
    
    return {
        'models': models,
        'predictions': predictions,
        'metrics': metrics,
        'y_val': y_val,
        'X_val': X_val
    }


def train_ensemble(all_predictions, all_actuals):
    """Train Ridge meta-learner on model predictions"""
    # Stack predictions
    model_names = ['lightgbm', 'xgboost', 'catboost']
    
    X_meta = []
    y_meta = []
    
    for preds, actual in zip(all_predictions, all_actuals):
        if all(m in preds for m in model_names):
            row = [preds[m] for m in model_names]
            X_meta.append(np.column_stack(row))
            y_meta.append(actual)
    
    if not X_meta:
        return None
    
    X_meta = np.vstack(X_meta)
    y_meta = np.concatenate(y_meta)
    
    meta_learner = Ridge(alpha=0.1, random_state=42)
    meta_learner.fit(X_meta, y_meta)
    
    return meta_learner


def main():
    """Main entry point"""
    print("\n" + "=" * 60)
    print("RETRAINING WITH OPTIMIZED PARAMETERS")
    print(f"Started: {datetime.now()}")
    print("=" * 60)
    
    # Load data and params
    df = load_features_safe()
    best_params = load_best_params()
    
    print(f"\nLoaded optimized parameters:")
    for model, params in best_params.items():
        print(f"  {model}: {len(params)} parameters")
    
    # Create series_id if needed
    if 'series_id' not in df.columns:
        if 'id' in df.columns:
            df['series_id'] = df['id']
        else:
            df['series_id'] = df['item_id'].astype(str) + '_' + df['store_id'].astype(str)
    
    products = df['series_id'].unique()
    print(f"\nRetraining {len(products)} products with optimized parameters...")
    
    feature_cols = get_feature_columns(df)
    
    all_results = []
    all_predictions = []
    all_actuals = []
    
    for i, product_id in enumerate(products):
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(products)}")
        
        result = train_product_models(df, product_id, best_params, feature_cols)
        
        if result is None:
            continue
        
        # Save models
        product_dir = SAMPLED_DIR / product_id.replace('/', '_')
        product_dir.mkdir(parents=True, exist_ok=True)
        
        for model_name, model in result['models'].items():
            with open(product_dir / f'{model_name}.pkl', 'wb') as f:
                pickle.dump(model, f)
        
        # Save validation predictions
        val_preds = pd.DataFrame({
            'y_true': result['y_val'],
            **{f'{m}_pred': result['predictions'][m] for m in result['predictions']}
        })
        val_preds.to_parquet(product_dir / 'val_predictions.parquet')
        
        # Collect results
        product_result = {'product_id': product_id}
        for model_name, metrics in result['metrics'].items():
            product_result[f'{model_name}_rmse'] = metrics['rmse']
            product_result[f'{model_name}_mae'] = metrics['mae']
            product_result[f'{model_name}_directional_accuracy'] = metrics['dir_acc']
        
        all_results.append(product_result)
        all_predictions.append(result['predictions'])
        all_actuals.append(result['y_val'])
        
        # Memory cleanup
        if (i + 1) % 100 == 0:
            gc.collect()
            if GPU_AVAILABLE:
                torch.cuda.empty_cache()
    
    print(f"\n✓ Trained {len(all_results)} product models")
    
    # Train ensemble
    print("\nTraining ensemble meta-learner...")
    meta_learner = train_ensemble(all_predictions, all_actuals)
    
    if meta_learner:
        with open(ENSEMBLE_DIR / 'global_meta_learner.pkl', 'wb') as f:
            pickle.dump(meta_learner, f)
        
        print(f"✓ Ensemble weights:")
        for name, weight in zip(['lightgbm', 'xgboost', 'catboost'], meta_learner.coef_):
            print(f"    {name}: {weight:.4f}")
        print(f"    intercept: {meta_learner.intercept_:.4f}")
    
    # Calculate ensemble predictions and metrics
    print("\nCalculating ensemble metrics...")
    for i, (preds, actual) in enumerate(zip(all_predictions, all_actuals)):
        if all(m in preds for m in ['lightgbm', 'xgboost', 'catboost']):
            X_ens = np.column_stack([preds['lightgbm'], preds['xgboost'], preds['catboost']])
            ens_pred = np.clip(meta_learner.predict(X_ens), 0, None)
            
            all_results[i]['ensemble_rmse'] = np.sqrt(mean_squared_error(actual, ens_pred))
            all_results[i]['ensemble_mae'] = mean_absolute_error(actual, ens_pred)
            all_results[i]['ensemble_directional_accuracy'] = calculate_directional_accuracy(actual, ens_pred)
    
    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_parquet(METRICS_DIR / 'detailed_results_optimized.parquet')
    results_df.to_csv(METRICS_DIR / 'detailed_results_optimized.csv', index=False)
    
    # Print summary
    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS SUMMARY")
    print("=" * 60)
    
    print("\nMean metrics across all products:")
    for model in ['lightgbm', 'xgboost', 'catboost', 'ensemble']:
        rmse_col = f'{model}_rmse'
        dir_col = f'{model}_directional_accuracy'
        if rmse_col in results_df.columns:
            rmse = results_df[rmse_col].mean()
            dir_acc = results_df[dir_col].mean()
            print(f"  {model:12s}: RMSE={rmse:.4f}, DirAcc={dir_acc:.2f}%")
    
    # Save summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'products_trained': len(all_results),
        'metrics': {}
    }
    for model in ['lightgbm', 'xgboost', 'catboost', 'ensemble']:
        rmse_col = f'{model}_rmse'
        dir_col = f'{model}_directional_accuracy'
        if rmse_col in results_df.columns:
            summary['metrics'][model] = {
                'rmse': float(results_df[rmse_col].mean()),
                'directional_accuracy': float(results_df[dir_col].mean())
            }
    
    with open(METRICS_DIR / 'optimized_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Results saved to: {METRICS_DIR}")
    print("\n" + "=" * 60)
    print("RETRAINING COMPLETE")
    print(f"Finished: {datetime.now()}")
    print("=" * 60)


if __name__ == "__main__":
    main()

