import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))

from batteryml.pipeline import Pipeline, build_dataset
from batteryml.builders import MODELS
from batteryml.data import DataBundle

import random

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def train_ensemble_seed(config_path, dataset, device, epochs=1000, seed=1):
    pipeline = Pipeline(config_path=config_path, workspace='workspaces_temp')
    n_samples = len(dataset.train_data)
    n_proper = int(0.8 * n_samples)
    
    set_seed(seed)
    indices = np.random.permutation(n_samples)
    proper_idx = indices[:n_proper]
    
    proper_feature = dataset.train_data.feature[proper_idx]
    proper_label = dataset.train_data.label[proper_idx]
    
    temp_databundle = DataBundle(
        train_feature=proper_feature,
        train_label=proper_label,
        test_feature=dataset.test_data.feature,
        test_label=dataset.test_data.label,
        feature_transformation=None,
        label_transformation=None
    )
    
    pipeline.config['model']['epochs'] = epochs
    if 'LMDN' in pipeline.config['model']['name']:
        eol_soh = pipeline.config.get('label', {}).get('eol_soh', 0.80)
        pipeline.config['model']['eol_soh'] = eol_soh
        
    model = MODELS.build(pipeline.config['model'])
    model.workspace = Path('workspaces_temp')
    model.label_transformation = dataset.label_transformation
    model.to(device)
    
    model.fit(temp_databundle, timestamp='temp_ensemble', seed=seed)
    return model

def main():
    os.makedirs('checkpoints', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    datasets_dict = {
        'matr_1': 'configs/baselines/nn_models/lmdn/matr_1.yaml',
        'matr_2': 'configs/baselines/nn_models/lmdn/matr_2.yaml',
        'hust': 'configs/baselines/nn_models/lmdn/hust.yaml',
        'snl': 'configs/baselines/nn_models/lmdn/snl.yaml',
        'clo': 'configs/baselines/nn_models/lmdn/clo.yaml'
    }
    
    # Symlink/copy seed 0 checkpoints for consistent naming
    for slug in datasets_dict.keys():
        src = f'checkpoints/lmdn_{slug}.ckpt'
        dst = f'checkpoints/lmdn_{slug}_seed_0.ckpt'
        if os.path.exists(src):
            if os.path.exists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(src), dst)
            print(f"Created symlink: {dst} -> {src}")
            
    for slug, cfg_path in datasets_dict.items():
        print(f"\n==================================================")
        print(f"TRAINING LMDN ENSEMBLE SEEDS FOR: {slug.upper()}")
        print(f"==================================================")
        
        # Load dataset
        pipeline = Pipeline(config_path=cfg_path, workspace='workspaces_temp')
        dataset, _ = build_dataset(pipeline.config, device='cpu')
        
        for seed in [1, 2]:
            print(f"--- Training LMDN (Seed {seed}) ---")
            model = train_ensemble_seed(cfg_path, dataset, device, epochs=1000, seed=seed)
            torch.save(model.state_dict(), f'checkpoints/lmdn_{slug}_seed_{seed}.ckpt')
            print(f"Checkpoint saved: checkpoints/lmdn_{slug}_seed_{seed}.ckpt")
            
        # Clean up memory
        import gc
        del dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    print("\nEnsemble training completed successfully.")

if __name__ == '__main__':
    main()
