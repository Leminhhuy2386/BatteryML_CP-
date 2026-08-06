import os
import sys
import pickle
import torch
import random
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))

from conformal_prediction_experiment import load_data, get_base_model
from batteryml.pipeline import Pipeline, build_dataset
from batteryml.builders import MODELS
from batteryml.data.databundle import DataBundle

# Force PyTorch model imports so they register
import batteryml.models.rul_predictors


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train_sklearn_hcc_models(X_train, y_train, model_name, seed=0, epsilon=1e-3, n_folds=5):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    models = []
    error_models = []
    
    residuals_all = []
    sigmas_all = []
    
    for train_idx, val_idx in kf.split(X_train):
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_va, y_va = X_train[val_idx], y_train[val_idx]
        
        # Train primary
        model = get_base_model(model_name, seed)
        model.fit(X_tr, y_tr)
        models.append(model)
        
        # Train error estimator
        y_tr_pred = model.predict(X_tr)
        residuals_tr = np.abs(y_tr - y_tr_pred)
        error_model = RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=seed)
        error_model.fit(X_tr, residuals_tr)
        error_models.append(error_model)
        
        # Calculate calibration values for validation fold
        y_va_pred = model.predict(X_va)
        residuals_va = np.abs(y_va - y_va_pred)
        sigmas_va = np.clip(error_model.predict(X_va), epsilon, None)
        
        residuals_all.extend(residuals_va)
        sigmas_all.extend(sigmas_va)
        
    return models, error_models, np.array(residuals_all), np.array(sigmas_all)


def train_deep_model(config_path, model_name, dataset, device, epochs=200, seed=0, lr=None):
    pipeline = Pipeline(config_path=config_path, workspace='workspaces_temp')
    n_samples = len(dataset.train_data)
    n_proper = int(0.8 * n_samples)
    
    set_seed(seed)
    indices = np.random.permutation(n_samples)
    proper_idx = indices[:n_proper]
    cal_idx = indices[n_proper:]
    
    proper_feature = dataset.train_data.feature[proper_idx]
    proper_label = dataset.train_data.label[proper_idx]
    cal_feature = dataset.train_data.feature[cal_idx]
    cal_label = dataset.train_data.label[cal_idx]
    
    temp_databundle = DataBundle(
        train_feature=proper_feature,
        train_label=proper_label,
        test_feature=dataset.test_data.feature,
        test_label=dataset.test_data.label,
        feature_transformation=None,
        label_transformation=None
    )
    
    pipeline.config['model']['epochs'] = epochs
    if lr is not None:
        pipeline.config['model']['lr'] = lr
    # Pass dataset-specific eol_soh to LMDN model configuration
    if 'LMDN' in pipeline.config['model']['name']:
        eol_soh = pipeline.config.get('label', {}).get('eol_soh', 0.80)
        pipeline.config['model']['eol_soh'] = eol_soh
    model = MODELS.build(pipeline.config['model'])
    model.workspace = Path('workspaces_temp')
    model.label_transformation = dataset.label_transformation
    model.to(device)
    
    print(f"Training {model_name} (epochs={epochs})...")
    model.fit(temp_databundle, timestamp='temp', seed=seed)
    
    # Compute residuals on proper train and calibration split
    model.eval()
    with torch.no_grad():
        pred_proper = model(proper_feature.to(device), label=None).cpu()
        pred_cal = model(cal_feature.to(device), label=None).cpu()
        
    if dataset.label_transformation is not None:
        y_proper_phys = dataset.label_transformation.inverse_transform(proper_label).numpy()
        pred_proper_phys = dataset.label_transformation.inverse_transform(pred_proper).numpy()
        y_cal_phys = dataset.label_transformation.inverse_transform(cal_label).numpy()
        pred_cal_phys = dataset.label_transformation.inverse_transform(pred_cal).numpy()
    else:
        y_proper_phys = proper_label.numpy()
        pred_proper_phys = pred_proper.numpy()
        y_cal_phys = cal_label.numpy()
        pred_cal_phys = pred_cal.numpy()
        
    residuals_proper = np.abs(y_proper_phys - pred_proper_phys)
    residuals_cal = np.abs(y_cal_phys - pred_cal_phys)
    
    X_proper_flat = proper_feature.view(len(proper_feature), -1).numpy()
    X_cal_flat = cal_feature.view(len(cal_feature), -1).numpy()
    
    # Train Random Forest error model
    error_model = RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=seed)
    error_model.fit(X_proper_flat, residuals_proper)
    
    return model, error_model, cal_idx, residuals_cal, X_cal_flat


def main():
    os.makedirs('checkpoints', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    datasets_dict = {
        'matr_1': {
            'sklearn_cfg': 'configs/baselines/sklearn/variance_model/matr_1.yaml',
            'lstm_cfg': 'configs/baselines/nn_models/lstm/matr_1.yaml',
            'lmdn_cfg': 'configs/baselines/nn_models/lmdn/matr_1.yaml'
        },
        'matr_2': {
            'sklearn_cfg': 'configs/baselines/sklearn/variance_model/matr_2.yaml',
            'lstm_cfg': 'configs/baselines/nn_models/lstm/matr_2.yaml',
            'lmdn_cfg': 'configs/baselines/nn_models/lmdn/matr_2.yaml'
        },
        'hust': {
            'sklearn_cfg': 'configs/baselines/sklearn/variance_model/hust.yaml',
            'lstm_cfg': 'configs/baselines/nn_models/lstm/hust.yaml',
            'lmdn_cfg': 'configs/baselines/nn_models/lmdn/hust.yaml'
        },
        'snl': {
            'sklearn_cfg': 'configs/baselines/sklearn/variance_model/snl.yaml',
            'lstm_cfg': 'configs/baselines/nn_models/snl.yaml',  # Snl configs do not have subdirectories in baseline config repo
            'lmdn_cfg': 'configs/baselines/nn_models/lmdn/snl.yaml'
        },
        'clo': {
            'sklearn_cfg': 'configs/baselines/sklearn/variance_model/clo.yaml',
            'lstm_cfg': 'configs/baselines/nn_models/lstm/clo.yaml',
            'lmdn_cfg': 'configs/baselines/nn_models/lmdn/clo.yaml'
        }
    }
    
    # Fix potential config directory references: snl lstm baseline config could be inside baselines/nn_models/lstm/snl.yaml
    for slug in datasets_dict.keys():
        if slug == 'snl':
            p_lstm = Path('configs/baselines/nn_models/lstm/snl.yaml')
            if p_lstm.exists():
                datasets_dict[slug]['lstm_cfg'] = str(p_lstm)
                
    for slug, cfgs in datasets_dict.items():
        print(f"\n==================================================")
        print(f"TRAINING ALL MODELS ON DATASET: {slug.upper()}")
        print(f"==================================================")
        
        # 1. Train Sklearn Models (Ridge & RF)
        print(f"--- Training Ridge & RF ---")
        X_train, y_train, X_test, y_test = load_data(cfgs['sklearn_cfg'])
        
        # Ridge
        ridge_models, ridge_errors, ridge_res, ridge_sigmas = train_sklearn_hcc_models(X_train, y_train, 'ridge')
        with open(f'checkpoints/ridge_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'models': ridge_models,
                'errors': ridge_errors,
                'cal_residuals': ridge_res,
                'cal_sigmas': ridge_sigmas
            }, f)
            
        # RF
        rf_models, rf_errors, rf_res, rf_sigmas = train_sklearn_hcc_models(X_train, y_train, 'rf')
        with open(f'checkpoints/rf_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'models': rf_models,
                'errors': rf_errors,
                'cal_residuals': rf_res,
                'cal_sigmas': rf_sigmas
            }, f)
            
        # 2. Train DL Models (LSTM & LMDN)
        print(f"--- Training LSTM & LMDN ---")
        
        # Load LSTM config
        pipeline_lstm = Pipeline(config_path=cfgs['lstm_cfg'], workspace='workspaces_temp')
        dataset, _ = build_dataset(pipeline_lstm.config, device='cpu')
        lstm_epochs = pipeline_lstm.config['model'].get('epochs', 1000)
        lstm_lr = pipeline_lstm.config['model'].get('lr', None)
        
        # LSTM
        lstm_model, lstm_error, lstm_cal_idx, lstm_cal_res, lstm_cal_flat = train_deep_model(
            cfgs['lstm_cfg'], 'LSTM', dataset, device, epochs=lstm_epochs, lr=lstm_lr
        )
        torch.save(lstm_model.state_dict(), f'checkpoints/lstm_{slug}.ckpt')
        with open(f'checkpoints/lstm_error_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'error_model': lstm_error,
                'cal_idx': lstm_cal_idx,
                'cal_residuals': lstm_cal_res,
                'cal_flat': lstm_cal_flat
            }, f)
            
        # Load LMDN config
        pipeline_lmdn = Pipeline(config_path=cfgs['lmdn_cfg'], workspace='workspaces_temp')
        lmdn_epochs = pipeline_lmdn.config['model'].get('epochs', 1000)
        lmdn_lr = pipeline_lmdn.config['model'].get('lr', None)
        
        # LMDN
        lmdn_model, lmdn_error, lmdn_cal_idx, lmdn_cal_res, lmdn_cal_flat = train_deep_model(
            cfgs['lmdn_cfg'], 'LMDN', dataset, device, epochs=lmdn_epochs, lr=lmdn_lr
        )
        torch.save(lmdn_model.state_dict(), f'checkpoints/lmdn_{slug}.ckpt')
        with open(f'checkpoints/lmdn_error_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'error_model': lmdn_error,
                'cal_idx': lmdn_cal_idx,
                'cal_residuals': lmdn_cal_res,
                'cal_flat': lmdn_cal_flat
            }, f)
            
    print("\nAll model checkpoints for all 5 datasets successfully saved to checkpoints/ folder.")


if __name__ == '__main__':
    main()
