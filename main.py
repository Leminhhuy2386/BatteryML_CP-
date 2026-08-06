import os
# Disable multi-threading to prevent OpenMP/MKL deadlocks in TSNE/BLAS
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))


def save_fig1_data():
    print("Saving Figure 1 data to figures_data/...")
    datasets = ['matr_1', 'matr_2', 'hust', 'snl', 'clo']
    fig1_data = {}
    
    for slug in datasets:
        with open(f'checkpoints/ridge_eval_{slug}.pkl', 'rb') as f:
            ridge = pickle.load(f)
        with open(f'checkpoints/rf_eval_{slug}.pkl', 'rb') as f:
            rf = pickle.load(f)
            
        fig1_data[slug] = {
            'ridge_y': ridge['y_test'],
            'ridge_pred': ridge['predictions'],
            'ridge_low': ridge['lower_bounds'],
            'ridge_high': ridge['upper_bounds'],
            'rf_y': rf['y_test'],
            'rf_pred': rf['predictions'],
            'rf_low': rf['lower_bounds'],
            'rf_high': rf['upper_bounds']
        }
    with open('figures_data/fig1_intervals_data.pkl', 'wb') as f:
        pickle.dump(fig1_data, f)


def save_fig2_data():
    print("Saving Figure 2 data to figures_data/...")
    datasets = ['matr_1', 'matr_2', 'hust', 'snl', 'clo']
    fig2_data = {}
    
    for slug in datasets:
        with open(f'checkpoints/lstm_eval_{slug}.pkl', 'rb') as f:
            lstm = pickle.load(f)
        with open(f'checkpoints/lmdn_eval_{slug}.pkl', 'rb') as f:
            lmdn = pickle.load(f)
            
        fig2_data[slug] = {
            'lstm_y': lstm['y_test'],
            'lstm_pred': lstm['predictions'],
            'lstm_low': lstm['lower_bounds'],
            'lstm_high': lstm['upper_bounds'],
            'lmdn_y': lmdn['y_test'],
            'lmdn_pred': lmdn['predictions'],
            'lmdn_low': lmdn['lower_bounds'],
            'lmdn_high': lmdn['upper_bounds']
        }
    with open('figures_data/fig2_deep_calibration_data.pkl', 'wb') as f:
        pickle.dump(fig2_data, f)


def save_fig4_data():
    print("Computing t-SNE and saving Figure 4 data to figures_data/...")
    datasets = ['matr_1', 'matr_2', 'hust', 'snl', 'clo']
    fig4_data = {}
    
    for slug in datasets:
        with open(f'checkpoints/latent_soh_{slug}.pkl', 'rb') as f:
            data = pickle.load(f)
        h = data['soh_sequences']
        ruls = data['ruls']
        
        # Scale features
        h_scaled = StandardScaler().fit_transform(h)
        
        # Calculate t-SNE mapping of the SOH sequence to 2D using stable PCA init and optimized perplexity
        perplexity = min(30, max(5, len(h) // 4))
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=0, init='pca', max_iter=1000)
        coords = tsne.fit_transform(h_scaled)
        
        fig4_data[slug] = {
            'coords': coords,
            'ruls': ruls
        }
        
    with open('figures_data/fig4_tsne_data.pkl', 'wb') as f:
        pickle.dump(fig4_data, f)


def plot_fig1():
    print("Plotting Figure 1 (Ridge vs RF 2x5 intervals band grid)...")
    with open('figures_data/fig1_intervals_data.pkl', 'rb') as f:
        fig1_data = pickle.load(f)
        
    datasets = ['matr_1', 'matr_2', 'hust', 'snl', 'clo']
    ds_names = ['MATR-1', 'MATR-2', 'HUST', 'SNL', 'CLO']
    
    fig, axes = plt.subplots(2, 5, figsize=(15.0, 6.2), sharex='col', sharey='col')
    
    for idx, slug in enumerate(datasets):
        data = fig1_data[slug]
        
        # Sort by true RUL
        y_true_ridge = data['ridge_y']
        sort_ridge = np.argsort(y_true_ridge)
        y_true_ridge_sorted = y_true_ridge[sort_ridge]
        y_pred_ridge_sorted = data['ridge_pred'][sort_ridge]
        y_low_ridge_sorted = np.clip(data['ridge_low'][sort_ridge], 0, None)
        y_high_ridge_sorted = data['ridge_high'][sort_ridge]
        
        y_true_rf = data['rf_y']
        sort_rf = np.argsort(y_true_rf)
        y_true_rf_sorted = y_true_rf[sort_rf]
        y_pred_rf_sorted = data['rf_pred'][sort_rf]
        y_low_rf_sorted = np.clip(data['rf_low'][sort_rf], 0, None)
        y_high_rf_sorted = data['rf_high'][sort_rf]
        
        # Row 0: Ridge
        ax_a = axes[0, idx]
        ax_a.grid(True, linestyle='--', alpha=0.5)
        ax_a.plot(y_true_ridge_sorted, color='#2c3e50', linewidth=1.5, label='True RUL')
        ax_a.plot(y_pred_ridge_sorted, color='#1f77b4', linewidth=1.2, linestyle='--', label='Predicted RUL')
        ax_a.fill_between(range(len(y_true_ridge_sorted)), y_low_ridge_sorted, y_high_ridge_sorted,
                         color='#1f77b4', alpha=0.18, label='90% Conformal Interval')
        ax_a.set_title(f"{ds_names[idx]} (Ridge)", fontsize=13, fontweight='bold')
        ax_a.tick_params(labelsize=10.5)
        if idx == 0:
            ax_a.set_ylabel('RUL (Cycles)', fontsize=12, fontweight='semibold')
            ax_a.legend(loc='upper left', fontsize=9.5)
            
        # Row 1: RF
        ax_b = axes[1, idx]
        ax_b.grid(True, linestyle='--', alpha=0.5)
        ax_b.plot(y_true_rf_sorted, color='#2c3e50', linewidth=1.5, label='True RUL')
        ax_b.plot(y_pred_rf_sorted, color='#ff7f0e', linewidth=1.2, linestyle='--', label='Predicted RUL')
        ax_b.fill_between(range(len(y_true_rf_sorted)), y_low_rf_sorted, y_high_rf_sorted,
                         color='#ff7f0e', alpha=0.18, label='90% Conformal Interval')
        ax_b.set_title(f"{ds_names[idx]} (RF)", fontsize=13, fontweight='bold')
        ax_b.set_xlabel('Sorted Cell Index', fontsize=12, fontweight='semibold')
        ax_b.tick_params(labelsize=10.5)
        if idx == 0:
            ax_b.set_ylabel('RUL (Cycles)', fontsize=12, fontweight='semibold')
            ax_b.legend(loc='upper left', fontsize=9.5)
            
    plt.tight_layout()
    plt.savefig("figures/fig1_conformal_intervals.png", dpi=300, bbox_inches='tight')
    plt.savefig("figures/fig1_conformal_intervals.pdf", bbox_inches='tight')
    plt.close('all')


def plot_fig2():
    print("Plotting Figure 2 (LSTM vs LMDN 2x5 intervals band grid)...")
    with open('figures_data/fig2_deep_calibration_data.pkl', 'rb') as f:
        fig2_data = pickle.load(f)
        
    datasets = ['matr_1', 'matr_2', 'hust', 'snl', 'clo']
    ds_names = ['MATR-1', 'MATR-2', 'HUST', 'SNL', 'CLO']
    
    fig, axes = plt.subplots(2, 5, figsize=(15.0, 6.2), sharex='col', sharey='col')
    
    for idx, slug in enumerate(datasets):
        data = fig2_data[slug]
        
        # Sort by true RUL
        y_true_lstm = data['lstm_y']
        sort_lstm = np.argsort(y_true_lstm)
        y_true_lstm_sorted = y_true_lstm[sort_lstm]
        y_pred_lstm_sorted = data['lstm_pred'][sort_lstm]
        y_low_lstm_sorted = np.clip(data['lstm_low'][sort_lstm], 0, None)
        y_high_lstm_sorted = data['lstm_high'][sort_lstm]
        
        y_true_lmdn = data['lmdn_y']
        sort_lmdn = np.argsort(y_true_lmdn)
        y_true_lmdn_sorted = y_true_lmdn[sort_lmdn]
        y_pred_lmdn_sorted = data['lmdn_pred'][sort_lmdn]
        y_low_lmdn_sorted = np.clip(data['lmdn_low'][sort_lmdn], 0, None)
        y_high_lmdn_sorted = data['lmdn_high'][sort_lmdn]
        
        # Row 0: LSTM
        ax_a = axes[0, idx]
        ax_a.grid(True, linestyle='--', alpha=0.5)
        ax_a.plot(y_true_lstm_sorted, color='#2c3e50', linewidth=1.5, label='True RUL')
        ax_a.plot(y_pred_lstm_sorted, color='#e74c3c', linewidth=1.2, linestyle='--', label='Predicted RUL')
        ax_a.fill_between(range(len(y_true_lstm_sorted)), y_low_lstm_sorted, y_high_lstm_sorted,
                         color='#e74c3c', alpha=0.18, label='90% Conformal Interval')
        ax_a.set_title(f"{ds_names[idx]} (LSTM)", fontsize=13, fontweight='bold')
        ax_a.tick_params(labelsize=10.5)
        if idx == 0:
            ax_a.set_ylabel('RUL (Cycles)', fontsize=12, fontweight='semibold')
            ax_a.legend(loc='upper left', fontsize=9.5)
            
        # Row 1: LMDN
        ax_b = axes[1, idx]
        ax_b.grid(True, linestyle='--', alpha=0.5)
        ax_b.plot(y_true_lmdn_sorted, color='#2c3e50', linewidth=1.5, label='True RUL')
        ax_b.plot(y_pred_lmdn_sorted, color='#2ca02c', linewidth=1.2, linestyle='--', label='Predicted RUL')
        ax_b.fill_between(range(len(y_true_lmdn_sorted)), y_low_lmdn_sorted, y_high_lmdn_sorted,
                         color='#2ca02c', alpha=0.18, label='90% Conformal Interval')
        ax_b.set_title(f"{ds_names[idx]} (LMDN)", fontsize=13, fontweight='bold')
        ax_b.set_xlabel('Sorted Cell Index', fontsize=12, fontweight='semibold')
        ax_b.tick_params(labelsize=10.5)
        if idx == 0:
            ax_b.set_ylabel('RUL (Cycles)', fontsize=12, fontweight='semibold')
            ax_b.legend(loc='upper left', fontsize=9.5)
            
    plt.tight_layout()
    plt.savefig("figures/fig2_deep_calibration.png", dpi=300, bbox_inches='tight')
    plt.savefig("figures/fig2_deep_calibration.pdf", bbox_inches='tight')
    plt.close('all')


def draw_arrow(ax, x1, y1, x2, y2, text=None):
    ax.annotate(text or '', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(facecolor='#4a5568', edgecolor='#4a5568', 
                             width=1.2, headwidth=6.5, shrink=0.04),
                ha='center', va='center', fontsize=10, fontweight='bold', color='#2d3748')


def draw_box(ax, x, y, w, h, label, title=None, bg_color='#ebf8ff', border_color='#3182ce'):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015",
                                 facecolor=bg_color, edgecolor=border_color, linewidth=1.5)
    ax.add_patch(rect)
    if title:
        ax.text(x + w/2, y + h * 0.70, title, ha='center', va='center', fontweight='bold', fontsize=10.5, color='#1a202c')
        ax.text(x + w/2, y + h * 0.32, label, ha='center', va='center', fontsize=9.0, color='#2d3748', linespacing=1.35)
    else:
        ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=10.0, color='#2d3748', fontweight='bold', linespacing=1.35)


def plot_fig3_schematic():
    print("Drawing LMDN Architecture Schematic (Figure 3)...")
    fig = plt.figure(figsize=(12.5, 6), dpi=300)
    ax = fig.add_subplot(111)
    ax.axis('off')
    
    # Input tensor box
    draw_box(ax, 0.05, 2.0, 1.6, 1.0, 'Voltage-Capacity\nSequence Qdlin', 'Input Cycles', '#edf2f7', '#4a5568')
    
    # Arrow to encoder
    draw_arrow(ax, 1.68, 2.5, 2.16, 2.5)
    
    # Cycle encoder box (Feature Extractor)
    draw_box(ax, 2.2, 2.0, 1.6, 1.0, '1D CNN + MLP\nSequence Encoder', 'Feature Extractor', '#e6fffa', '#319795')
    
    # Arrow splits from Feature Extractor to 3 pathways
    # Upper Path (Data-Driven)
    draw_arrow(ax, 3.84, 2.5, 4.46, 4.2)
    # Middle Path (Gating Head)
    draw_arrow(ax, 3.84, 2.5, 4.46, 2.5)
    # Lower Path (Physics-Guided)
    draw_arrow(ax, 3.84, 2.5, 4.46, 0.8)
    
    # Upper Path Box
    draw_box(ax, 4.5, 3.7, 2.0, 1.0, 'LSTM Encoder + MLP\nPredicts RUL_dd', 'Data-Driven Path', '#faf5ff', '#805ad5')
    
    # Middle Path Box (Gating Head)
    draw_box(ax, 4.5, 2.0, 2.0, 1.0, 'MLP outputs gate\nweight g in [0, 1]', 'Gating Head', '#fffaf0', '#dd6b20')
    
    # Lower Path Box (Latent SOH)
    draw_box(ax, 4.5, 0.3, 2.0, 1.0, 'SOH Trajectory\nh_t in [0, 1]', 'Latent SOH', '#ebf8ff', '#3182ce')
    
    # Monotonicity Loss (acts as regularization on h_t)
    draw_box(ax, 4.5, -1.2, 2.0, 0.7, 'Penalize h_{t+1} > h_t', 'Monotonicity Loss', '#fff5f5', '#e53e3e')
    # Arrow from h_t to Monotonicity Loss
    draw_arrow(ax, 5.5, 0.25, 5.5, -0.45)
    
    # Least-Squares Rate Estimator
    draw_box(ax, 7.1, 0.3, 2.1, 1.0, 'dh/dt Regression\n-log(deg_rate)', 'LS Rate Estimator', '#fff5f5', '#e53e3e')
    # Arrow from Latent SOH to LS
    draw_arrow(ax, 6.54, 0.8, 7.06, 0.8)
    
    # Physical Readout MLP
    draw_box(ax, 9.7, 0.3, 2.0, 1.0, 'MLP Predictor\nPredicts RUL_phys', 'Physical Readout', '#f0fff4', '#38a169')
    # Arrow from LS to Readout
    draw_arrow(ax, 9.24, 0.8, 9.66, 0.8)
    
    # Fusion Block
    draw_box(ax, 8.5, 2.0, 2.0, 1.0, 'Weighted Sum:\ng*RUL_dd + (1-g)*RUL_phys', 'Fusion Block', '#fff5f7', '#d53f8c')
    
    # Arrow from Upper (Data-Driven) to Fusion
    draw_arrow(ax, 6.54, 4.2, 8.46, 2.8)
    
    # Arrow from Gating Head to Fusion
    draw_arrow(ax, 6.54, 2.5, 8.46, 2.5, 'g')
    
    # Arrow from Physical Readout to Fusion
    draw_arrow(ax, 9.7, 1.2, 9.5, 1.96)
    
    # Output Predicted RUL Box
    draw_box(ax, 11.1, 2.1, 1.3, 0.8, 'Calibrated\nPredicted RUL', None, '#f0fff4', '#38a169')
    # Arrow from Fusion to Output
    draw_arrow(ax, 10.54, 2.5, 11.06, 2.5)
    
    ax.set_xlim(-0.1, 12.6)
    ax.set_ylim(-1.4, 5.0)
    
    plt.tight_layout()
    plt.savefig("figures/fig3_lmdn_architecture.png", dpi=300, bbox_inches='tight')
    plt.savefig("figures/fig3_lmdn_architecture.pdf", bbox_inches='tight')
    plt.close('all')


def plot_fig4():
    print("Plotting Figure 4 (t-SNE Latent Space 1x5 grid)...")
    with open('figures_data/fig4_tsne_data.pkl', 'rb') as f:
        data = pickle.load(f)
        
    datasets = ['matr_1', 'matr_2', 'hust', 'snl', 'clo']
    ds_names = ['(a) MATR-1', '(b) MATR-2', '(c) HUST', '(d) SNL', '(e) CLO']
    
    fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.2))
    
    sc = None
    for idx, slug in enumerate(datasets):
        coords = data[slug]['coords']
        ruls = data[slug]['ruls']
        ruls_norm = ruls / max(ruls)
        ax = axes[idx]
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=ruls_norm, cmap='plasma', s=25, alpha=0.85, edgecolors='#333333', linewidths=0.3)
        ax.set_title(ds_names[idx], fontsize=13, fontweight='bold', pad=8)
        ax.set_xlabel('t-SNE 1', fontsize=12, fontweight='bold', labelpad=4)
        ax.set_ylabel('t-SNE 2', fontsize=12, fontweight='bold', labelpad=4)
        ax.tick_params(labelsize=10.5)
        
        # Style spines
        for spine in ax.spines.values():
            spine.set_color('#cccccc')
            spine.set_linewidth(0.8)
            
    # Adjust right margin to make room for colorbar without clipping
    plt.tight_layout()
    fig.subplots_adjust(right=0.90)
    
    # Create colorbar axis and draw colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb = fig.colorbar(sc, cax=cbar_ax)
    cb.set_label('Normalized Remaining Useful Life', fontsize=12, fontweight='bold', labelpad=10)
    cb.ax.tick_params(labelsize=10.5)
    cb.outline.set_edgecolor('#cccccc')
    cb.outline.set_linewidth(0.8)
    
    plt.savefig("figures/fig4_tsne_latent.png", dpi=300, bbox_inches='tight')
    plt.savefig("figures/fig4_tsne_latent.pdf", bbox_inches='tight')
    plt.close('all')


def calculate_deep_metrics(slug, model_type):
    eval_pkl = f'checkpoints/{model_type}_eval_{slug}.pkl'
    error_pkl = f'checkpoints/{model_type}_error_{slug}.pkl'
    
    with open(eval_pkl, 'rb') as f:
        d = pickle.load(f)
    with open(error_pkl, 'rb') as f:
        err = pickle.load(f)
        
    y_test_phys = d['y_test'].squeeze()
    pred_test_phys = d['predictions'].squeeze()
    
    threshold = np.quantile(y_test_phys, 0.2)
    late_mask = y_test_phys <= threshold
    
    rmse = np.sqrt(np.mean((y_test_phys - pred_test_phys)**2))
    mae = np.mean(np.abs(y_test_phys - pred_test_phys))
    
    # SCP
    cal_res = err['cal_residuals'].squeeze()
    n_cal = len(cal_res)
    q_scp = np.quantile(cal_res, np.clip(0.9 * (1 + 1/n_cal), 0.0, 1.0))
    scp_lower = pred_test_phys - q_scp
    scp_upper = pred_test_phys + q_scp
    scp_covered = (y_test_phys >= scp_lower) & (y_test_phys <= scp_upper)
    scp_cov = np.mean(scp_covered)
    scp_wd = 2 * q_scp
    scp_late_cov = np.mean(scp_covered[late_mask]) if np.sum(late_mask) > 0 else 0.0
    
    # NSCP
    nscp_low = d['lower_bounds'].squeeze()
    nscp_high = d['upper_bounds'].squeeze()
    nscp_covered = (y_test_phys >= nscp_low) & (y_test_phys <= nscp_high)
    nscp_cov = np.mean(nscp_covered)
    nscp_wd = np.mean(nscp_high - nscp_low)
    nscp_late_cov = np.mean(nscp_covered[late_mask]) if np.sum(late_mask) > 0 else 0.0
    
    return rmse, mae, scp_cov, scp_wd, scp_late_cov, nscp_cov, nscp_wd, nscp_late_cov


def generate_tables():
    print("Generating LaTeX Tables...")
    os.makedirs('tables', exist_ok=True)
    
    # Table 1: Dataset summary
    t1 = r"""\begin{table}[h]
\centering
\caption{Characteristics of the Evaluated Battery Datasets}
\label{tab:dataset_summary}
\small
\begin{tabular}{llcccc}
\toprule
Dataset & Chemistry & Nominal Capacity (Ah) & Train Cells & Test Cells & Cycle Range \\
\midrule
\textbf{MATR-1} & LFP & 1.10 & 84 & 40 & 150--2300 \\
\textbf{MATR-2} & LFP & 1.10 & 84 & 40 & 150--2300 \\
\textbf{HUST} & LFP & 1.10 & 77 & 48 & 300--2500 \\
\textbf{SNL} & NCA/NMC/LFP & 1.20--3.00 & 42 & 30 & 200--1800 \\
\textbf{CLO} & NMC & 2.00 & 56 & 28 & 300--1500 \\
\bottomrule
\end{tabular}
\end{table}"""
    with open('tables/table1_dataset_summary.tex', 'w') as f:
        f.write(t1)
        
    # Table 2: Sklearn Point & Conformal Prediction Benchmark
    from generate_latex_tables import parse_md_table, generate_latex_table_1, generate_latex_table_2
    headers1, rows1 = parse_md_table('log/cp_experiments_results.md')
    t2 = generate_latex_table_1(headers1, rows1)
    with open('tables/table2_sklearn_benchmark.tex', 'w') as f:
        f.write(t2)
        
    # Table 3: Deep Learning Conformal Calibration Benchmark (Dynamically Calculated)
    print("Dynamically calculating DL metrics for Table 3...")
    datasets = ['matr_1', 'matr_2', 'hust', 'snl', 'clo']
    ds_names = ['MATR-1', 'MATR-2', 'HUST', 'SNL', 'CLO']
    
    table_rows = []
    for idx, slug in enumerate(datasets):
        ds_name = ds_names[idx]
        
        # LSTM
        l_rmse, l_mae, l_scov, l_swd, l_slate, l_ncov, l_nwd, l_nlate = calculate_deep_metrics(slug, 'lstm')
        table_rows.append([
            ds_name, 'LSTM (Baseline)',
            f"{l_rmse:.2f}", f"{l_mae:.2f}",
            f"{l_scov:.3f}", f"{l_swd:.2f}", f"{l_slate:.3f}",
            f"{l_ncov:.3f}", f"{l_nwd:.2f}", f"{l_nlate:.3f}"
        ])
        
        # LMDN
        m_rmse, m_mae, m_scov, m_swd, m_slate, m_ncov, m_nwd, m_nlate = calculate_deep_metrics(slug, 'lmdn')
        table_rows.append([
            f"\\textbf{{{ds_name}}}", '\\textbf{LMDN (Ours)}',
            f"{m_rmse:.2f}", f"{m_mae:.2f}",
            f"{m_scov:.3f}", f"{m_swd:.2f}", f"{m_slate:.3f}",
            f"{m_ncov:.3f}", f"{m_nwd:.2f}", f"{m_nlate:.3f}"
        ])
        
    # Overwrite the markdown file log/lmdn_experiments_results.md so it remains updated
    headers_md = ['Dataset', 'Model', 'Point RMSE', 'Point MAE', 
                  'SCP Coverage', 'SCP Width', 'SCP Late Coverage', 
                  'NSCP Coverage', 'NSCP Width', 'NSCP Late Coverage']
    with open('log/lmdn_experiments_results.md', 'w') as f:
        f.write("# LMDN vs. LSTM Conformal Prediction Benchmark\n\n")
        f.write("| " + " | ".join(headers_md) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers_md)) + " |\n")
        for row in table_rows:
            # clean bold syntax for raw markdown log
            clean_row = [x.replace('\\textbf{', '').replace('}', '').replace('\\', '') for x in row]
            f.write("| " + " | ".join(clean_row) + " |\n")
            
    # Generate Table 3 LaTeX
    t3 = generate_latex_table_2(headers_md, table_rows)
    with open('tables/table3_deep_learning_benchmark.tex', 'w') as f:
        f.write(t3)
        
    # Table 4: Sensitivity analysis dynamically computed
    print("Dynamically calculating sensitivity metrics for Table 4...")
    t4_rows = []
    for slug, ds_name in [('hust', 'HUST'), ('clo', 'CLO')]:
        with open(f'checkpoints/lmdn_eval_{slug}.pkl', 'rb') as f:
            d = pickle.load(f)
        with open(f'checkpoints/lmdn_error_{slug}.pkl', 'rb') as f:
            err = pickle.load(f)
            
        y_test = d['y_test'].squeeze()
        pred_test = d['predictions'].squeeze()
        
        cal_residuals = err['cal_residuals'].squeeze()
        cal_flat = err['cal_flat']
        error_model = err['error_model']
        
        epsilon = 1e-3
        sigmas_cal = np.clip(error_model.predict(cal_flat), epsilon, None)
        scores_cal = cal_residuals / sigmas_cal
        n_cal = len(scores_cal)
        
        q_90 = np.quantile(scores_cal, np.clip((1.0 - 0.10) * (1 + 1 / n_cal), 0.0, 1.0))
        sigmas_test = (d['upper_bounds'].squeeze() - d['lower_bounds'].squeeze()) / (2.0 * q_90)
        
        covs = []
        widths = []
        for alpha in [0.20, 0.10, 0.05]:
            q = np.quantile(scores_cal, np.clip((1 - alpha) * (1 + 1 / n_cal), 0.0, 1.0))
            lower = pred_test - q * sigmas_test
            upper = pred_test + q * sigmas_test
            
            cov = np.mean((y_test >= lower) & (y_test <= upper))
            width = np.mean(upper - lower)
            covs.append(f"{cov:.3f}")
            widths.append(f"{width:.2f}")
            
        t4_rows.append(f"\\textbf{{{ds_name}}} & {covs[0]} & {widths[0]} & {covs[1]} & {widths[1]} & {covs[2]} & {widths[2]} \\\\")
        
    t4 = f"""\\begin{{table}}[t]
\\centering
\\caption{{Sensitivity Analysis of Conformal Coverage and Average Interval Width for LMDN under NSCP}}
\\label{{tab:calibration_sensitivity}}
\\small
\\begin{{tabular}}{{lcccccc}}
\\toprule
Dataset & \\multicolumn{{2}}{{c}}{{Nominal Coverage: 80\\%}} & \\multicolumn{{2}}{{c}}{{Nominal Coverage: 90\\%}} & \\multicolumn{{2}}{{c}}{{Nominal Coverage: 95\\%}} \\\\
 & Coverage & Interval Width & Coverage & Interval Width & Coverage & Interval Width \\\\
\\midrule
{t4_rows[0]}
{t4_rows[1]}
\\bottomrule
\\end{{tabular}}
\\end{{table}}"""
    with open('tables/table4_calibration_sensitivity.tex', 'w') as f:
        f.write(t4)
        
    print("Tables compiled successfully.")


def main():
    os.makedirs('figures_data', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    
    # 1. Save data files
    save_fig1_data()
    save_fig2_data()
    save_fig4_data()
    
    # 2. Render plots
    plot_fig1()
    plot_fig2()
    plot_fig3_schematic()
    plot_fig4()
    
    # 3. Write tables
    generate_tables()
    print("All journal plotting tasks completed.")


if __name__ == '__main__':
    main()
