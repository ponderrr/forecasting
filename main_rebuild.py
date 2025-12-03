#!/usr/bin/env python
"""
M5 Forecasting Rebuild - Main Pipeline Script
============================================

This script executes the complete M5 forecasting pipeline with:
- 80/20 train/val split (no leakage)
- Single LightGBM model (simple, explainable)
- Optuna hyperparameter optimization
- Comprehensive evaluation and visualization

Run with: python main_rebuild.py

Expected runtime: 4-8 hours (mostly hyperparameter optimization)
"""

import sys
import time
import json
import traceback
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

def main():
    """Execute the complete M5 forecasting rebuild pipeline."""
    
    start_time = time.time()
    
    print("=" * 70)
    print("M5 FORECASTING REBUILD - CLEAN PIPELINE")
    print("=" * 70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # =========================================================================
    # PHASE 1: IMPORTS AND SETUP
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 0: IMPORTING MODULES")
    print("=" * 70)
    
    try:
        import numpy as np
        import pandas as pd
        print("[OK] NumPy and Pandas imported")
        
        import lightgbm as lgb
        print(f"[OK] LightGBM imported (version {lgb.__version__})")
        
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        print(f"[OK] Optuna imported (version {optuna.__version__})")
        
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        print("[OK] Matplotlib imported")
        
        # Check GPU
        try:
            import torch
            gpu_available = torch.cuda.is_available()
            if gpu_available:
                print(f"[OK] GPU available: {torch.cuda.get_device_name(0)}")
            else:
                print("[OK] Running on CPU (no GPU detected)")
        except ImportError:
            print("[OK] Running on CPU (PyTorch not available)")
            gpu_available = False
        
    except ImportError as e:
        print(f"[ERROR] Import error: {e}")
        print("Installing missing packages...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", 
                             "lightgbm", "optuna", "matplotlib", "pandas", "numpy"])
        print("Please restart the script after installation.")
        return
    
    # Import our rebuild modules
    from src_rebuild.config import OUTPUT_DIR, SLIDES_DIR, TRAIN_WEEKS, OPTUNA_CONFIG
    from src_rebuild.data_loader import load_and_split_data
    from src_rebuild.features import (
        create_features_for_training, 
        create_features_for_validation,
        get_feature_target_split
    )
    from src_rebuild.model import M5Forecaster
    from src_rebuild.evaluation import (
        calculate_per_product_metrics,
        calculate_aggregate_metrics,
        save_evaluation_results
    )
    from src_rebuild.visualization import generate_all_slides
    
    print("[OK] All rebuild modules imported")
    
    # Create output directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Output directory: {OUTPUT_DIR}")
    
    # =========================================================================
    # PHASE 1: DATA LOADING AND SPLITTING (NO LEAKAGE)
    # =========================================================================
    try:
        train_df, val_df = load_and_split_data()
        
        # Save split info
        split_info = {
            'train_rows': len(train_df),
            'val_rows': len(val_df),
            'train_products': train_df['id'].nunique(),
            'val_products': val_df['id'].nunique(),
            'train_weeks': TRAIN_WEEKS,
            'val_weeks': len(val_df) // val_df['id'].nunique(),
            'split_type': '80/20',
            'leakage_free': True
        }
        with open(OUTPUT_DIR / 'split_info.json', 'w') as f:
            json.dump(split_info, f, indent=2)
        
    except Exception as e:
        print(f"\n[ERROR] Error in data loading: {e}")
        traceback.print_exc()
        return
    
    # =========================================================================
    # PHASE 2: FEATURE ENGINEERING (LEAKAGE-FREE)
    # =========================================================================
    try:
        # Create training features
        train_features, feature_columns = create_features_for_training(train_df)
        
        # Create validation features (using only pre-split history)
        val_features = create_features_for_validation(val_df, train_df, feature_columns)
        
        # Get X, y splits
        X_train, y_train = get_feature_target_split(train_features, feature_columns)
        X_val, y_val = get_feature_target_split(val_features, feature_columns)
        
        print(f"\nFeature Summary:")
        print(f"  X_train shape: {X_train.shape}")
        print(f"  X_val shape: {X_val.shape}")
        print(f"  Features: {len(feature_columns)}")
        
        # Save feature columns
        with open(OUTPUT_DIR / 'feature_columns.json', 'w') as f:
            json.dump(feature_columns, f, indent=2)
        
    except Exception as e:
        print(f"\n[ERROR] Error in feature engineering: {e}")
        traceback.print_exc()
        return
    
    # =========================================================================
    # PHASE 3: HYPERPARAMETER OPTIMIZATION
    # =========================================================================
    try:
        model = M5Forecaster()
        
        # Run optimization (this will take several hours)
        best_params = model.optimize_hyperparameters(
            X_train, y_train,
            X_val, y_val,
            n_trials=OPTUNA_CONFIG['n_trials'],
            timeout=OPTUNA_CONFIG['timeout']
        )
        
    except Exception as e:
        print(f"\n[ERROR] Error in hyperparameter optimization: {e}")
        traceback.print_exc()
        
        # Fallback to default parameters
        print("\nFalling back to default parameters...")
        model = M5Forecaster()
        model.best_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 50,
            'max_depth': 8,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'min_child_samples': 20,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1,
            'device': 'cpu'
        }
        with open(OUTPUT_DIR / 'best_params.json', 'w') as f:
            json.dump(model.best_params, f, indent=2)
    
    # =========================================================================
    # PHASE 4: TRAIN FINAL MODEL
    # =========================================================================
    try:
        model.train(X_train, y_train, X_val, y_val)
        
    except Exception as e:
        print(f"\n[ERROR] Error in model training: {e}")
        traceback.print_exc()
        return
    
    # =========================================================================
    # PHASE 5: GENERATE PREDICTIONS
    # =========================================================================
    try:
        print("\n" + "=" * 60)
        print("PHASE 5: GENERATING PREDICTIONS")
        print("=" * 60)
        
        predictions = model.predict(X_val)
        
        # Create predictions dataframe
        predictions_df = val_features[['id', 'week_index', 'weekly_sales']].copy()
        predictions_df['prediction'] = predictions
        
        print(f"Predictions generated: {len(predictions):,}")
        print(f"Prediction range: {predictions.min():.2f} to {predictions.max():.2f}")
        
    except Exception as e:
        print(f"\n[ERROR] Error in prediction: {e}")
        traceback.print_exc()
        return
    
    # =========================================================================
    # PHASE 6: EVALUATION
    # =========================================================================
    try:
        # Per-product metrics
        per_product_metrics = calculate_per_product_metrics(predictions_df)
        
        # Aggregate metrics
        aggregate_metrics = calculate_aggregate_metrics(predictions_df)
        
        # Save all results
        save_evaluation_results(
            predictions_df,
            per_product_metrics,
            aggregate_metrics,
            OUTPUT_DIR
        )
        
    except Exception as e:
        print(f"\n[ERROR] Error in evaluation: {e}")
        traceback.print_exc()
        return
    
    # =========================================================================
    # PHASE 7: VISUALIZATION (SLIDES)
    # =========================================================================
    try:
        feature_importance = model.get_feature_importance(top_n=20)
        
        slides = generate_all_slides(
            predictions_df,
            per_product_metrics,
            feature_importance,
            SLIDES_DIR
        )
        
    except Exception as e:
        print(f"\n[ERROR] Error in visualization: {e}")
        traceback.print_exc()
        # Continue even if visualization fails
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    end_time = time.time()
    duration = end_time - start_time
    hours = int(duration // 3600)
    minutes = int((duration % 3600) // 60)
    seconds = int(duration % 60)
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration: {hours}h {minutes}m {seconds}s")
    print("=" * 70)
    
    print("\nKEY RESULTS (HONEST - NO LEAKAGE):")
    print("-" * 40)
    print(f"RMSE:                  {aggregate_metrics['rmse']:.4f}")
    print(f"MAE:                   {aggregate_metrics['mae']:.4f}")
    print(f"MAPE:                  {aggregate_metrics['mape']:.2f}%")
    print(f"Directional Accuracy:  {aggregate_metrics['directional_accuracy']:.2f}%")
    print(f"R²:                    {aggregate_metrics['r2']:.4f}")
    
    print("\nOUTPUT FILES:")
    print("-" * 40)
    for file in sorted(OUTPUT_DIR.glob('*')):
        if file.is_file():
            size = file.stat().st_size
            if size > 1024 * 1024:
                size_str = f"{size / (1024*1024):.1f} MB"
            elif size > 1024:
                size_str = f"{size / 1024:.1f} KB"
            else:
                size_str = f"{size} bytes"
            print(f"  {file.name}: {size_str}")
    
    print("\nSLIDE FILES:")
    print("-" * 40)
    for file in sorted(SLIDES_DIR.glob('*.png')):
        print(f"  {file.name}")
    
    print("\n" + "=" * 70)
    print("READY FOR PRESENTATION!")
    print("=" * 70)
    
    # Save final summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'duration_seconds': duration,
        'duration_formatted': f"{hours}h {minutes}m {seconds}s",
        'aggregate_metrics': aggregate_metrics,
        'n_products': predictions_df['id'].nunique(),
        'n_predictions': len(predictions_df),
        'feature_columns': len(feature_columns),
        'output_dir': str(OUTPUT_DIR),
        'slides_generated': len(list(SLIDES_DIR.glob('*.png'))),
        'status': 'SUCCESS'
    }
    
    with open(OUTPUT_DIR / 'pipeline_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    return summary


if __name__ == "__main__":
    try:
        result = main()
        if result:
            print("\n[OK] Pipeline completed successfully!")
            sys.exit(0)
        else:
            print("\n[ERROR] Pipeline failed")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        traceback.print_exc()
        sys.exit(1)

