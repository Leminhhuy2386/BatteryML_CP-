import os
import sys
import pickle
import torch
import numpy as np
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))

from conformal_prediction_experiment import load_data
from batteryml.pipeline import Pipeline, build_dataset
from batteryml.builders import MODELS

# Force PyTorch model imports so they register
import batteryml.models.rul_predictors


def exact_conformal_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n_cal = len(scores)
    k = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
    if k <= 0:
        return 0.0
    if k > n_cal:
        return float("inf")
    return float(np.sort(scores)[k - 1])


def run_sklearn_eval(pkl_path, X_test, y_test, alpha=0.1, epsilon=1e-3):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    models = data['models']
    error_models = data['errors']
    cal_residuals = data['cal_residuals']
    cal_sigmas = data['cal_sigmas']
    
    scores = cal_residuals / cal_sigmas
    q_val = exact_conformal_quantile(scores, alpha)
    
    y_test_preds = np.mean([m.predict(X_test) for m in models], axis=0)
    sigmas_test = np.clip(np.mean([em.predict(X_test) for em in error_models], axis=0), epsilon, None)
    
    lower_bounds = y_test_preds - q_val * sigmas_test
    upper_bounds = y_test_preds + q_val * sigmas_test
    
    return y_test, y_test_preds, lower_bounds, upper_bounds


def run_deep_eval(config_path, ckpt_path, error_pkl_path, dataset, device, alpha=0.1, epsilon=1e-3):
    pipeline = Pipeline(config_path=config_path, workspace='workspaces_temp')
    # Pass dataset-specific eol_soh to LMDN model configuration
    if 'LMDN' in pipeline.config['model']['name']:
        eol_soh = pipeline.config.get('label', {}).get('eol_soh', 0.80)
        pipeline.config['model']['eol_soh'] = eol_soh
    model = MODELS.build(pipeline.config['model'])
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.label_transformation = dataset.label_transformation
    model.to(device)
    model.eval()
    
    with open(error_pkl_path, 'rb') as f:
        err_data = pickle.load(f)
        
    error_model = err_data['error_model']
    cal_residuals = err_data['cal_residuals']
    
    # Predict on test set
    feature_test = dataset.test_data.feature.to(device)
    with torch.no_grad():
        pred_test = model(feature_test, label=None).cpu()
        
    if dataset.label_transformation is not None:
        y_test_phys = dataset.label_transformation.inverse_transform(dataset.test_data.label).numpy()
        pred_test_phys = dataset.label_transformation.inverse_transform(pred_test).numpy()
    else:
        y_test_phys = dataset.test_data.label.numpy()
        pred_test_phys = pred_test.numpy()
        
    X_test_flat = dataset.test_data.feature.view(len(dataset.test_data.feature), -1).numpy()
    
    # Calculate sigmas
    sigmas_cal = np.clip(error_model.predict(err_data['cal_flat']), epsilon, None)
    sigmas_test = np.clip(error_model.predict(X_test_flat), epsilon, None)
    
    scores_cal = cal_residuals / sigmas_cal
    q_nscp = exact_conformal_quantile(scores_cal, alpha)
    
    lower_bounds = pred_test_phys - q_nscp * sigmas_test
    upper_bounds = pred_test_phys + q_nscp * sigmas_test
    
    return y_test_phys, pred_test_phys, lower_bounds, upper_bounds, model


def extract_latent_soh(model, dataset, device):
    model.eval()
    with torch.no_grad():
        feature_train = dataset.train_data.feature.to(device)
        feature_test = dataset.test_data.feature.to(device)
        
        features = torch.cat([feature_train, feature_test], dim=0)
        
        if features.ndim == 3:
            features = features.unsqueeze(1)
        B, C, H, W = features.size()
        x = features.permute(0, 2, 1, 3).contiguous().view(B, H, -1)
        
        if hasattr(model, 'feature_extractor') and hasattr(model, 'soh_head'):
            x_flat = x.view(B * H, -1)
            z = model.feature_extractor(x_flat)
            h = model.soh_head(z).view(B, H).cpu().numpy()
        elif hasattr(model, 'lstm') and hasattr(model, 'soh_head'):
            lstm_out, _ = model.lstm(x)
            h = model.soh_head(lstm_out).view(B, H).cpu().numpy()
        elif hasattr(model, 'cycle_encoder'):
            x_flat = x.view(B * H, -1)
            h = model.cycle_encoder(x_flat).view(B, H).cpu().numpy()
        else:
            h = np.zeros((B, H))
        
        labels_train = dataset.train_data.label
        labels_test = dataset.test_data.label
        labels = torch.cat([labels_train, labels_test], dim=0)
        if dataset.label_transformation is not None:
            ruls = dataset.label_transformation.inverse_transform(labels).numpy()
        else:
            ruls = labels.numpy()
            
    return h, ruls


def main():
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
            'lstm_cfg': 'configs/baselines/nn_models/lstm/snl.yaml',
            'lmdn_cfg': 'configs/baselines/nn_models/lmdn/snl.yaml'
        },
        'clo': {
            'sklearn_cfg': 'configs/baselines/sklearn/variance_model/clo.yaml',
            'lstm_cfg': 'configs/baselines/nn_models/lstm/clo.yaml',
            'lmdn_cfg': 'configs/baselines/nn_models/lmdn/clo.yaml'
        }
    }
    
    # Fix potential config directory references: snl lstm baseline config could be inside configs/baselines/nn_models/lstm/snl.yaml
    for slug in datasets_dict.keys():
        if slug == 'snl':
            p_lstm = Path('configs/baselines/nn_models/lstm/snl.yaml')
            if p_lstm.exists():
                datasets_dict[slug]['lstm_cfg'] = str(p_lstm)
                
    for slug, cfgs in datasets_dict.items():
        print(f"\n==================================================")
        print(f"EVALUATING ALL MODELS ON DATASET: {slug.upper()}")
        print(f"==================================================")
        
        # 1. Evaluate Sklearn
        print(f"--- Evaluating Sklearn (Ridge & RF) ---")
        _, _, X_test, y_test = load_data(cfgs['sklearn_cfg'])
        
        # Ridge
        ridge_y, ridge_pred, ridge_low, ridge_high = run_sklearn_eval(
            f'checkpoints/ridge_{slug}.pkl', X_test, y_test
        )
        with open(f'checkpoints/ridge_eval_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'y_test': ridge_y,
                'predictions': ridge_pred,
                'lower_bounds': ridge_low,
                'upper_bounds': ridge_high
            }, f)
            
        # RF
        rf_y, rf_pred, rf_low, rf_high = run_sklearn_eval(
            f'checkpoints/rf_{slug}.pkl', X_test, y_test
        )
        with open(f'checkpoints/rf_eval_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'y_test': rf_y,
                'predictions': rf_pred,
                'lower_bounds': rf_low,
                'upper_bounds': rf_high
            }, f)
            
        # 2. Evaluate DL Models
        print(f"--- Evaluating DL (LSTM & LMDN) ---")
        pipeline = Pipeline(config_path=cfgs['lstm_cfg'], workspace='workspaces_temp')
        dataset, _ = build_dataset(pipeline.config, device='cpu')
        
        # LSTM
        lstm_y, lstm_pred, lstm_low, lstm_high, _ = run_deep_eval(
            cfgs['lstm_cfg'], f'checkpoints/lstm_{slug}.ckpt', f'checkpoints/lstm_error_{slug}.pkl', dataset, device
        )
        with open(f'checkpoints/lstm_eval_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'y_test': lstm_y,
                'predictions': lstm_pred,
                'lower_bounds': lstm_low,
                'upper_bounds': lstm_high
            }, f)
            
        # LMDN
        lmdn_y, lmdn_pred, lmdn_low, lmdn_high, lmdn_model = run_deep_eval(
            cfgs['lmdn_cfg'], f'checkpoints/lmdn_{slug}.ckpt', f'checkpoints/lmdn_error_{slug}.pkl', dataset, device
        )
        with open(f'checkpoints/lmdn_eval_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'y_test': lmdn_y,
                'predictions': lmdn_pred,
                'lower_bounds': lmdn_low,
                'upper_bounds': lmdn_high
            }, f)
            
        # 3. Extract Latent SOH sequence
        print(f"--- Extracting Latent SOH ---")
        h, ruls = extract_latent_soh(lmdn_model, dataset, device)
        with open(f'checkpoints/latent_soh_{slug}.pkl', 'wb') as f:
            pickle.dump({
                'soh_sequences': h,
                'ruls': ruls
            }, f)
            
    print("\nAll model predictions and conformal bounds evaluated successfully.")


if __name__ == '__main__':
    main()
