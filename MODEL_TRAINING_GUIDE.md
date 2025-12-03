# Model Training Guide - What to Tell Your Friend

## Quick Answer: "Here's what I use for model training..."

### **Essential Stack for Model Training:**

1. **Environment:** Python venv (simple) or Conda (if doing deep learning)
2. **Core Libraries:** 
   - **LightGBM**, **XGBoost**, **CatBoost** (gradient boosting - fast & powerful)
   - OR **PyTorch**/ **TensorFlow** (deep learning - if they need neural networks)
3. **Optimization:** **Optuna** (the best hyperparameter optimizer - works with everything)
4. **GPU Support:** Enable GPU acceleration (saves hours/days of training time)

---

## What to Tell Them - Model Training Essentials

### 1. **Start with the Right Framework**

**For most ML projects (recommended):**
```bash
pip install lightgbm xgboost catboost scikit-learn optuna numpy pandas
```
✅ **Why:** These are the fastest, most reliable for structured data
✅ **GPU Support:** Built-in for XGBoost and CatBoost
✅ **Easy to use:** Minimal code, great results

**For deep learning (neural networks):**
```bash
# Use Conda for easier CUDA setup
conda install pytorch pytorch-cuda=12.1 -c pytorch -c nvidia
pip install optuna torchvision torchaudio
```
✅ **Why:** Better for images, text, complex patterns
⚠️ **Tradeoff:** More complex, slower training, needs GPU

### 2. **Use Optuna for Hyperparameter Optimization**

**Tell them:** "Always use Optuna - it's like having a smart assistant that finds the best settings automatically"

```python
import optuna
import lightgbm as lgb
from sklearn.model_selection import train_test_split

def objective(trial):
    # Suggest hyperparameters
    params = {
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3),
        'num_leaves': trial.suggest_int('num_leaves', 10, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
    }
    
    # Train model
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_val)
    error = mean_squared_error(y_val, predictions)
    
    return error

# Run optimization
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100)

# Get best parameters
print(f"Best params: {study.best_params}")
print(f"Best score: {study.best_value}")
```

✅ **Saves time:** Automatically finds best hyperparameters
✅ **Works everywhere:** PyTorch, TensorFlow, XGBoost, LightGBM
✅ **Visualization:** Built-in plots to see what works

### 3. **Enable GPU Acceleration**

**Tell them:** "If you have a GPU, USE IT - it's 10-100x faster"

**For XGBoost/CatBoost (tree-based):**
```python
# XGBoost GPU
import xgboost as xgb

params = {
    'tree_method': 'gpu_hist',  # Enable GPU
    'gpu_id': 0,
    # ... other params
}

model = xgb.XGBRegressor(**params)
```

**For PyTorch (deep learning):**
```python
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Move model and data to GPU
model = model.to(device)
data = data.to(device)
```

### 4. **Best Practices for Training**

#### ✅ **DO:**
- **Checkpointing:** Save models during training (in case it crashes)
- **Early Stopping:** Stop training when model stops improving
- **Train/Val/Test Split:** Always keep test set untouched until final evaluation
- **Monitor Training:** Track loss/metrics during training
- **Use Validation Set:** Don't optimize on test set!

#### ❌ **DON'T:**
- Don't train on your test set
- Don't forget to save your models
- Don't train without validation
- Don't skip hyperparameter optimization

### 5. **Complete Training Workflow Example**

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
import optuna
import pickle
from pathlib import Path

# 1. Load and prepare data
data = pd.read_csv('your_data.csv')
X = data.drop('target', axis=1)
y = data['target']

# 2. Split data (TRAIN -> VALIDATE -> TEST)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.2, random_state=42
)

# 3. Hyperparameter optimization with Optuna
def objective(trial):
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'num_leaves': trial.suggest_int('num_leaves', 20, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 10, 100),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
    }
    
    # Train with early stopping
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),  # Stop if no improvement
            lgb.log_evaluation(100)  # Print every 100 rounds
        ]
    )
    
    # Evaluate on validation set
    predictions = model.predict(X_val, num_iteration=model.best_iteration)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    
    return rmse

# Run optimization
print("Starting hyperparameter optimization...")
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)

print(f"\nBest params: {study.best_params}")
print(f"Best validation RMSE: {study.best_value:.4f}")

# 4. Train final model with best parameters
best_params = study.best_params
best_params.update({
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
})

train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

final_model = lgb.train(
    best_params,
    train_data,
    num_boost_round=1000,
    valid_sets=[train_data, val_data],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50),
        lgb.log_evaluation(100)
    ]
)

# 5. Evaluate on test set (ONLY ONCE!)
test_predictions = final_model.predict(X_test, num_iteration=final_model.best_iteration)
test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
print(f"\nFinal Test RMSE: {test_rmse:.4f}")

# 6. Save everything
MODELS_DIR = Path('models')
MODELS_DIR.mkdir(exist_ok=True)

# Save model
final_model.save_model(str(MODELS_DIR / 'best_model.txt'))

# Save best hyperparameters
with open(MODELS_DIR / 'best_params.pkl', 'wb') as f:
    pickle.dump(study.best_params, f)

# Save Optuna study (for analysis)
with open(MODELS_DIR / 'optuna_study.pkl', 'wb') as f:
    pickle.dump(study, f)

print("\n✅ Training complete! Model saved.")
```

---

## What I Actually Use in My Project

### My Training Pipeline:
1. **Feature Engineering** → Create features (lags, rolling stats, etc.)
2. **Data Split** → Train (70%) / Val (15%) / Test (15%)
3. **Model Training** → LightGBM, XGBoost, CatBoost (with early stopping)
4. **Hyperparameter Optimization** → Optuna (runs overnight, 100-150 trials)
5. **Model Saving** → Save best models + predictions
6. **Evaluation** → Metrics on validation set

### Key Libraries:
```python
# Core ML
lightgbm>=4.0.0      # Fast gradient boosting
xgboost>=2.0.0       # Another great gradient booster (GPU support)
catboost>=1.2.0      # Handles categorical features well (GPU support)

# Optimization
optuna>=3.3.0        # Hyperparameter optimization (THE BEST)

# Utilities
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0  # For data splitting, metrics
joblib>=1.3.0        # For saving models

# GPU Detection (optional)
torch>=2.0.0         # Just for checking if GPU available
```

### My Training Best Practices:
- ✅ **Checkpointing:** Save progress during long training runs
- ✅ **Early Stopping:** Stop when validation loss stops improving
- ✅ **GPU Acceleration:** Use GPU for XGBoost/CatBoost
- ✅ **Selective Learning:** Weight samples based on quality (advanced)
- ✅ **Ensemble Methods:** Combine multiple models for better results

---

## Quick Start Recommendations

### **For Your Friend Starting Model Training:**

#### **Option A: Quick Start (Traditional ML)**
```bash
# 1. Create environment
python -m venv ml_training
ml_training\Scripts\activate  # Windows
# source ml_training/bin/activate  # Mac/Linux

# 2. Install essentials
pip install lightgbm xgboost optuna numpy pandas scikit-learn

# 3. Start training!
python train_model.py
```

#### **Option B: Deep Learning**
```bash
# 1. Use Conda (easier for CUDA)
conda create -n dl_training python=3.11
conda activate dl_training

# 2. Install PyTorch with GPU
conda install pytorch pytorch-cuda=12.1 -c pytorch -c nvidia

# 3. Install optimization
pip install optuna numpy pandas

# 4. Start training!
python train_neural_net.py
```

---

## What to Tell Them - Summary

### **"For model training, here's what you need:"**

1. **Framework Choice:**
   - **LightGBM/XGBoost** for most projects (fast, reliable)
   - **PyTorch/TensorFlow** only if you need neural networks

2. **Environment:**
   - **Python venv** for traditional ML (simple)
   - **Conda** for deep learning (easier CUDA setup)

3. **Optimization:**
   - **Always use Optuna** - it's the best hyperparameter optimizer

4. **GPU:**
   - **Enable GPU** if you have one - it's way faster

5. **Best Practices:**
   - Train/Val/Test split
   - Early stopping
   - Save checkpoints
   - Monitor training metrics

### **"Start Simple, Scale Up:"**
1. Start with **LightGBM + Optuna** (easiest)
2. Add GPU acceleration if available
3. Move to deep learning only if needed

---

## Example Project Structure

```
your_project/
├── data/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── models/
│   ├── best_model.txt
│   ├── best_params.pkl
│   └── optuna_study.pkl
├── train.py          # Main training script
├── optimize.py       # Hyperparameter optimization
└── requirements.txt
```

---

## Bottom Line

**Tell them:** 

> "Use **LightGBM or XGBoost** with **Optuna** for optimization. Enable GPU if you have one. Always split your data (train/val/test), use early stopping, and save your models. Start simple, then scale up to deep learning only if you really need it."

**That's it!** This stack works for 90% of ML projects. 🚀




