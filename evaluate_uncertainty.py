import os
import sys
import torch
import numpy as np
import pickle
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))

from batteryml.pipeline import Pipeline, build_dataset
from batteryml.builders import MODELS

import random

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def enable_dropout(model):
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    datasets_dict = {
        'matr_1': 'configs/baselines/nn_models/lmdn/matr_1.yaml',
        'matr_2': 'configs/baselines/nn_models/lmdn/matr_2.yaml',
        'hust': 'configs/baselines/nn_models/lmdn/hust.yaml',
        'snl': 'configs/baselines/nn_models/lmdn/snl.yaml',
        'clo': 'configs/baselines/nn_models/lmdn/clo.yaml'
    }
    
    ds_names = {
        'matr_1': 'MATR-1',
        'matr_2': 'MATR-2',
        'hust': 'HUST',
        'snl': 'SNL',
        'clo': 'CLO'
    }
    
    results = {}
    
    for slug, cfg_path in datasets_dict.items():
        print(f"\nEvaluating uncertainty baselines for: {slug.upper()}")
        
        # Load dataset
        pipeline = Pipeline(config_path=cfg_path, workspace='workspaces_temp')
        if 'LMDN' in pipeline.config['model']['name']:
            eol_soh = pipeline.config.get('label', {}).get('eol_soh', 0.80)
            pipeline.config['model']['eol_soh'] = eol_soh
            
        dataset, _ = build_dataset(pipeline.config, device='cpu')
        y_test_phys = dataset.test_data.label
        if dataset.label_transformation is not None:
            y_test_phys = dataset.label_transformation.inverse_transform(y_test_phys).numpy().squeeze()
        else:
            y_test_phys = y_test_phys.numpy().squeeze()
            
        threshold = np.quantile(y_test_phys, 0.2)
        late_mask = y_test_phys <= threshold
        
        feature_test = dataset.test_data.feature.to(device)
        
        # Build model template
        model = MODELS.build(pipeline.config['model'])
        model.to(device)
        
        # 1. Conformal Prediction (NSCP)
        # Load existing CP NSCP results
        eval_pkl = f'checkpoints/lmdn_eval_{slug}.pkl'
        with open(eval_pkl, 'rb') as f:
            cp_data = pickle.load(f)
        nscp_low = cp_data['lower_bounds'].squeeze()
        nscp_high = cp_data['upper_bounds'].squeeze()
        
        nscp_covered = (y_test_phys >= nscp_low) & (y_test_phys <= nscp_high)
        nscp_cov = np.mean(nscp_covered)
        nscp_wd = np.mean(nscp_high - nscp_low)
        nscp_late = np.mean(nscp_covered[late_mask]) if np.sum(late_mask) > 0 else 0.0
        
        # 2. MC Dropout
        # Load seed 0 checkpoint
        model.load_state_dict(torch.load(f'checkpoints/lmdn_{slug}_seed_0.ckpt', map_location=device))
        model.eval()
        enable_dropout(model)
        
        mc_preds = []
        for _ in range(50):
            with torch.no_grad():
                pred_s = model(feature_test, label=None).cpu()
                if dataset.label_transformation is not None:
                    pred_phys = dataset.label_transformation.inverse_transform(pred_s).numpy().squeeze()
                else:
                    pred_phys = pred_s.numpy().squeeze()
                mc_preds.append(pred_phys)
                
        mc_preds = np.array(mc_preds) # shape: [50, B]
        mc_mean = np.mean(mc_preds, axis=0)
        mc_std = np.std(mc_preds, axis=0)
        
        # 90% confidence interval
        mc_low = mc_mean - 1.645 * mc_std
        mc_high = mc_mean + 1.645 * mc_std
        
        mc_covered = (y_test_phys >= mc_low) & (y_test_phys <= mc_high)
        mc_cov = np.mean(mc_covered)
        mc_wd = np.mean(mc_high - mc_low)
        mc_late = np.mean(mc_covered[late_mask]) if np.sum(late_mask) > 0 else 0.0
        
        # 3. Deep Ensemble (E=3)
        ens_preds = []
        for seed in [0, 1, 2]:
            model.load_state_dict(torch.load(f'checkpoints/lmdn_{slug}_seed_{seed}.ckpt', map_location=device))
            model.eval()
            with torch.no_grad():
                pred_s = model(feature_test, label=None).cpu()
                if dataset.label_transformation is not None:
                    pred_phys = dataset.label_transformation.inverse_transform(pred_s).numpy().squeeze()
                else:
                    pred_phys = pred_s.numpy().squeeze()
                ens_preds.append(pred_phys)
                
        ens_preds = np.array(ens_preds) # shape: [3, B]
        ens_mean = np.mean(ens_preds, axis=0)
        ens_std = np.std(ens_preds, axis=0)
        
        # 90% confidence interval
        ens_low = ens_mean - 1.645 * ens_std
        ens_high = ens_mean + 1.645 * ens_std
        
        ens_covered = (y_test_phys >= ens_low) & (y_test_phys <= ens_high)
        ens_cov = np.mean(ens_covered)
        ens_wd = np.mean(ens_high - ens_low)
        ens_late = np.mean(ens_covered[late_mask]) if np.sum(late_mask) > 0 else 0.0
        
        results[slug] = {
            'NSCP': (nscp_cov, nscp_wd, nscp_late),
            'MC': (mc_cov, mc_wd, mc_late),
            'Ensemble': (ens_cov, ens_wd, ens_late)
        }
        
        print(f"  NSCP: Cov={nscp_cov:.3f}, Width={nscp_wd:.2f}, Late Cov={nscp_late:.3f}")
        print(f"  MC Dropout: Cov={mc_cov:.3f}, Width={mc_wd:.2f}, Late Cov={mc_late:.3f}")
        print(f"  Ensemble: Cov={ens_cov:.3f}, Width={ens_wd:.2f}, Late Cov={ens_late:.3f}")

        # Clean up memory to avoid OOM
        import gc
        del dataset, cp_data, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    # Generate LaTeX Table 5
    latex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Uncertainty Quantification Benchmark on LMDN: Conformal Prediction (NSCP) vs. MC Dropout vs. Deep Ensemble (Nominal Confidence Level: 90\%)}",
        r"\label{tab:uncertainty_comparison}",
        r"\small",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Dataset & Uncertainty Model & Coverage & Mean Interval Width & Late Coverage (EOL Mask) \\",
        r"\midrule"
    ]
    
    current_ds = ""
    for slug in ['matr_1', 'matr_2', 'hust', 'snl', 'clo']:
        ds_name = ds_names[slug]
        for method_key, method_name in [('NSCP', 'NSCP (Conformal)'), ('MC', 'MC Dropout'), ('Ensemble', 'Deep Ensemble (E=3)')]:
            cov, wd, late = results[slug][method_key]
            
            # Format group header
            ds_cell = f"\\textbf{{{ds_name}}}" if ds_name != current_ds else ""
            current_ds = ds_name
            
            # Bold target-hitting coverages (>= 88% as standard tolerance)
            cov_str = f"\\textbf{{{cov:.3f}}}" if cov >= 0.88 else f"{cov:.3f}"
            late_str = f"\\textbf{{{late:.3f}}}" if late >= 0.88 else f"{late:.3f}"
            
            latex.append(f"{ds_cell} & {method_name} & {cov_str} & {wd:.2f} & {late_str} \\\\")
        latex.append(r"\midrule" if slug != 'clo' else "")
        
    latex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}"
    ])
    
    os.makedirs('tables', exist_ok=True)
    with open('tables/table5_uncertainty_comparison.tex', 'w') as f:
        f.write("\n".join(latex))
        
    # Append results to walkthrough.md
    walkthrough_path = '/home/huy.leminh/.gemini/antigravity-ide/brain/b31b2c33-9be6-4053-a8b3-4b8ab41f4591/walkthrough.md'
    with open(walkthrough_path, 'r') as f:
        walkthrough_content = f.read()
        
    # Find position to insert or overwrite Table 5
    if "## 6. Uncertainty Model Comparison" in walkthrough_content:
        # Strip old Table 5 section
        walkthrough_content = walkthrough_content.split("## 6. Uncertainty Model Comparison")[0].strip()
        
    # Build Markdown table
    md_table = [
        "\n\n## 6. Uncertainty Model Comparison (Table 5)",
        "\n*Nominal Confidence Level: 90%*",
        "\n| Dataset | Uncertainty Model | Coverage | Mean Interval Width | Late Coverage (EOL Mask) |",
        "\n| :--- | :--- | :---: | :---: | :---: |"
    ]
    for slug in ['matr_1', 'matr_2', 'hust', 'snl', 'clo']:
        ds_name = ds_names[slug]
        for method_key, method_name in [('NSCP', 'NSCP (Conformal)'), ('MC', 'MC Dropout'), ('Ensemble', 'Deep Ensemble (E=3)')]:
            cov, wd, late = results[slug][method_key]
            cov_str = f"**{cov:.3f}**" if cov >= 0.88 else f"{cov:.3f}"
            late_str = f"**{late:.3f}**" if late >= 0.88 else f"{late:.3f}"
            md_table.append(f"\n| **{ds_name}** | {method_name} | {cov_str} | {wd:.2f} | {late_str} |")
            
    with open(walkthrough_path, 'w') as f:
        f.write(walkthrough_content + "".join(md_table) + "\n")
        
    print("\nTable 5 generated and appended to walkthrough.md successfully.")

if __name__ == '__main__':
    main()
