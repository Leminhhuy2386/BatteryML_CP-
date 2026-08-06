import argparse
import numpy as np
import torch
import random
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from batteryml.pipeline import Pipeline


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(config_path):
    # Load dataset using BatteryML pipeline
    pipeline = Pipeline(config_path=config_path, workspace='workspaces_temp')
    # Build dataset (loads from cache if available, without training models)
    from batteryml.pipeline import build_dataset
    dataset, _ = build_dataset(pipeline.config, device='cpu')
    
    # Extract features
    X_train = dataset.train_data.feature.view(len(dataset.train_data.feature), -1).numpy()
    X_test = dataset.test_data.feature.view(len(dataset.test_data.feature), -1).numpy()
    
    # Extract targets on physical scale (cycles)
    if dataset.label_transformation is not None:
        y_train = dataset.label_transformation.inverse_transform(dataset.train_data.label).numpy()
        y_test = dataset.label_transformation.inverse_transform(dataset.test_data.label).numpy()
    else:
        y_train = dataset.train_data.label.numpy()
        y_test = dataset.test_data.label.numpy()
        
    return X_train, y_train, X_test, y_test


def get_base_model(name, seed):
    if name == 'ridge':
        return Ridge(alpha=1.0)
    elif name == 'rf':
        return RandomForestRegressor(n_estimators=100, random_state=seed)
    else:
        raise ValueError(f"Unknown base model: {name}")


def run_split_conformal(X_train, y_train, X_test, y_test, model_name, alpha, seed, n_trials=10):
    coverages = []
    widths = []
    late_coverages = []
    
    n_samples = len(X_train)
    n_proper = int(0.8 * n_samples)
    
    # Identify late-stage samples in test set (lowest 20% of RUL values)
    # i.e., cells that are closest to failure
    threshold = np.quantile(y_test, 0.2)
    late_mask = y_test <= threshold
    
    for trial in range(n_trials):
        trial_seed = seed + trial
        np.random.seed(trial_seed)
        indices = np.random.permutation(n_samples)
        proper_idx = indices[:n_proper]
        cal_idx = indices[n_proper:]
        
        X_proper, y_proper = X_train[proper_idx], y_train[proper_idx]
        X_cal, y_cal = X_train[cal_idx], y_train[cal_idx]
        
        # Fit primary model
        model = get_base_model(model_name, trial_seed)
        model.fit(X_proper, y_proper)
        
        # Calibration residuals
        y_cal_pred = model.predict(X_cal)
        residuals = np.abs(y_cal - y_cal_pred)
        
        # Conformal quantile
        n_cal = len(X_cal)
        q_val = np.quantile(residuals, np.clip((1 - alpha) * (1 + 1 / n_cal), 0.0, 1.0))
        
        # Predict on test
        y_test_pred = model.predict(X_test)
        lower_bound = y_test_pred - q_val
        upper_bound = y_test_pred + q_val
        
        # Coverage
        covered = (y_test >= lower_bound) & (y_test <= upper_bound)
        coverage = np.mean(covered)
        width = 2 * q_val
        
        coverages.append(coverage)
        widths.append(width)
        
        if np.sum(late_mask) > 0:
            late_coverages.append(np.mean(covered[late_mask]))
            
    return np.mean(coverages), np.mean(widths), np.mean(late_coverages) if late_coverages else 0.0


def run_normalized_split_conformal(X_train, y_train, X_test, y_test, model_name, alpha, seed, n_trials=10):
    coverages = []
    widths = []
    late_coverages = []
    
    n_samples = len(X_train)
    n_proper = int(0.8 * n_samples)
    epsilon = 1e-3
    
    threshold = np.quantile(y_test, 0.2)
    late_mask = y_test <= threshold
    
    for trial in range(n_trials):
        trial_seed = seed + trial
        np.random.seed(trial_seed)
        indices = np.random.permutation(n_samples)
        proper_idx = indices[:n_proper]
        cal_idx = indices[n_proper:]
        
        X_proper, y_proper = X_train[proper_idx], y_train[proper_idx]
        X_cal, y_cal = X_train[cal_idx], y_train[cal_idx]
        
        # Fit primary model
        model = get_base_model(model_name, trial_seed)
        model.fit(X_proper, y_proper)
        
        # Fit secondary difficulty estimator
        y_proper_pred = model.predict(X_proper)
        residuals_proper = np.abs(y_proper - y_proper_pred)
        error_model = RandomForestRegressor(n_estimators=100, random_state=trial_seed)
        error_model.fit(X_proper, residuals_proper)
        
        # Calibrate
        y_cal_pred = model.predict(X_cal)
        residuals_cal = np.abs(y_cal - y_cal_pred)
        sigmas_cal = np.clip(error_model.predict(X_cal), epsilon, None)
        scores = residuals_cal / sigmas_cal
        
        n_cal = len(X_cal)
        q_val = np.quantile(scores, np.clip((1 - alpha) * (1 + 1 / n_cal), 0.0, 1.0))
        
        # Predict on test
        y_test_pred = model.predict(X_test)
        sigmas_test = np.clip(error_model.predict(X_test), epsilon, None)
        
        lower_bound = y_test_pred - q_val * sigmas_test
        upper_bound = y_test_pred + q_val * sigmas_test
        
        covered = (y_test >= lower_bound) & (y_test <= upper_bound)
        coverage = np.mean(covered)
        width = np.mean(2 * q_val * sigmas_test)
        
        coverages.append(coverage)
        widths.append(width)
        
        if np.sum(late_mask) > 0:
            late_coverages.append(np.mean(covered[late_mask]))
            
    return np.mean(coverages), np.mean(widths), np.mean(late_coverages) if late_coverages else 0.0


def run_jackknife_plus(X_train, y_train, X_test, y_test, model_name, alpha, seed):
    n_samples = len(X_train)
    threshold = np.quantile(y_test, 0.2)
    late_mask = y_test <= threshold
    
    y_pred_cal = np.zeros(n_samples)
    residuals = np.zeros(n_samples)
    
    test_preds = np.zeros((n_samples, len(X_test)))
    
    for i in range(n_samples):
        X_proper = np.delete(X_train, i, axis=0)
        y_proper = np.delete(y_train, i, axis=0)
        
        model = get_base_model(model_name, seed)
        model.fit(X_proper, y_proper)
        
        y_pred_cal[i] = model.predict(X_train[i:i+1])[0]
        residuals[i] = np.abs(y_train[i] - y_pred_cal[i])
        
        test_preds[i, :] = model.predict(X_test)
        
    lower_bounds = np.zeros(len(X_test))
    upper_bounds = np.zeros(len(X_test))
    
    for j in range(len(X_test)):
        val_lower = test_preds[:, j] - residuals
        val_upper = test_preds[:, j] + residuals
        
        lower_bounds[j] = np.quantile(val_lower, alpha)
        upper_bounds[j] = np.quantile(val_upper, 1 - alpha)
        
    covered = (y_test >= lower_bounds) & (y_test <= upper_bounds)
    coverage = np.mean(covered)
    width = np.mean(upper_bounds - lower_bounds)
    
    late_coverage = np.mean(covered[late_mask]) if np.sum(late_mask) > 0 else 0.0
    return coverage, width, late_coverage


def run_hcc_cp(X_train, y_train, X_test, y_test, model_name, alpha, seed, n_folds=5):
    n_samples = len(X_train)
    threshold = np.quantile(y_test, 0.2)
    late_mask = y_test <= threshold
    epsilon = 1e-3
    
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    scores = []
    models = []
    error_models = []
    
    for train_idx, val_idx in kf.split(X_train):
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_va, y_va = X_train[val_idx], y_train[val_idx]
        
        model = get_base_model(model_name, seed)
        model.fit(X_tr, y_tr)
        models.append(model)
        
        y_tr_pred = model.predict(X_tr)
        residuals_tr = np.abs(y_tr - y_tr_pred)
        error_model = RandomForestRegressor(n_estimators=100, random_state=seed)
        error_model.fit(X_tr, residuals_tr)
        error_models.append(error_model)
        
        y_va_pred = model.predict(X_va)
        residuals_va = np.abs(y_va - y_va_pred)
        sigmas_va = np.clip(error_model.predict(X_va), epsilon, None)
        scores.extend(residuals_va / sigmas_va)
        
    scores = np.array(scores)
    q_val = np.quantile(scores, np.clip((1 - alpha) * (1 + 1 / n_samples), 0.0, 1.0))
    
    y_test_preds = np.mean([m.predict(X_test) for m in models], axis=0)
    sigmas_test = np.clip(np.mean([em.predict(X_test) for em in error_models], axis=0), epsilon, None)
    
    lower_bounds = y_test_preds - q_val * sigmas_test
    upper_bounds = y_test_preds + q_val * sigmas_test
    
    covered = (y_test >= lower_bounds) & (y_test <= upper_bounds)
    coverage = np.mean(covered)
    width = np.mean(upper_bounds - lower_bounds)
    
    late_coverage = np.mean(covered[late_mask]) if np.sum(late_mask) > 0 else 0.0
    return coverage, width, late_coverage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--model', type=str, default='ridge', choices=['ridge', 'rf'], help="Base model")
    parser.add_argument('--alpha', type=float, default=0.1, help="Significance level")
    parser.add_argument('--seed', type=int, default=0, help="Random seed")
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    print(f"Loading data for config: {args.config}")
    X_train, y_train, X_test, y_test = load_data(args.config)
    print(f"Data loaded successfully. Proper Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    print(f"Feature dimensions: {X_train.shape[1]}")
    
    base_model = get_base_model(args.model, args.seed)
    base_model.fit(X_train, y_train)
    y_test_pred = base_model.predict(X_test)
    point_rmse = np.sqrt(np.mean((y_test - y_test_pred) ** 2))
    point_mae = np.mean(np.abs(y_test - y_test_pred))
    print(f"Point Predictor RMSE: {point_rmse:.2f}, MAE: {point_mae:.2f}")
    
    scp_cov, scp_wd, scp_late = run_split_conformal(X_train, y_train, X_test, y_test, args.model, args.alpha, args.seed)
    print(f"SCP: Coverage={scp_cov:.3f}, Width={scp_wd:.2f}, Late Coverage={scp_late:.3f}")
    
    nscp_cov, nscp_wd, nscp_late = run_normalized_split_conformal(X_train, y_train, X_test, y_test, args.model, args.alpha, args.seed)
    print(f"NSCP: Coverage={nscp_cov:.3f}, Width={nscp_wd:.2f}, Late Coverage={nscp_late:.3f}")
    
    jk_cov, jk_wd, jk_late = run_jackknife_plus(X_train, y_train, X_test, y_test, args.model, args.alpha, args.seed)
    print(f"Jackknife+: Coverage={jk_cov:.3f}, Width={jk_wd:.2f}, Late Coverage={jk_late:.3f}")
    
    hcc_cov, hcc_wd, hcc_late = run_hcc_cp(X_train, y_train, X_test, y_test, args.model, args.alpha, args.seed)
    print(f"HCC-CP (Ours): Coverage={hcc_cov:.3f}, Width={hcc_wd:.2f}, Late Coverage={hcc_late:.3f}")
    
    print("---RESULTS_START---")
    print(f"{point_rmse:.2f},{point_mae:.2f},{scp_cov:.3f},{scp_wd:.2f},{scp_late:.3f},{nscp_cov:.3f},{nscp_wd:.2f},{nscp_late:.3f},{jk_cov:.3f},{jk_wd:.2f},{jk_late:.3f},{hcc_cov:.3f},{hcc_wd:.2f},{hcc_late:.3f}")
    print("---RESULTS_END---")


if __name__ == '__main__':
    main()
