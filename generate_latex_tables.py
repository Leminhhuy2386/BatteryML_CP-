import os

def parse_md_table(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # Find the table header line
    header_idx = -1
    for i, line in enumerate(lines):
        if line.strip().startswith('|') and 'Dataset' in line:
            header_idx = i
            break
            
    if header_idx == -1:
        raise ValueError(f"Could not find table header in {file_path}")
        
    headers = [h.strip() for h in lines[header_idx].split('|')[1:-1]]
    
    rows = []
    for line in lines[header_idx + 2:]:
        if line.strip().startswith('|'):
            row = [val.strip() for val in line.split('|')[1:-1]]
            rows.append(row)
            
    return headers, rows


def generate_latex_table_1(headers, rows):
    latex = []
    latex.append(r"\begin{table*}[t]")
    latex.append(r"\centering")
    latex.append(r"\caption{Main Point Predictor and Conformal Prediction Benchmark (Nominal Confidence Level: 90\%)}")
    latex.append(r"\label{tab:main_benchmark}")
    latex.append(r"\small")
    
    # We have 16 columns
    col_def = "ll" + "r" * 14
    latex.append(rf"\begin{{tabular}}{{{col_def}}}")
    latex.append(r"\toprule")
    
    # Double-row header for neatness
    latex.append(r"Dataset & Model & Point & Point & \multicolumn{3}{c}{SCP} & \multicolumn{3}{c}{NSCP} & \multicolumn{3}{c}{Jackknife+} & \multicolumn{3}{c}{HCC-CP (Ours)} \\")
    latex.append(r" & & RMSE & MAE & Cov. & Width & Late Cov. & Cov. & Width & Late Cov. & Cov. & Width & Late Cov. & Cov. & Width & Late Cov. \\")
    latex.append(r"\midrule")
    
    current_dataset = ""
    for r in rows:
        dataset, model = r[0], r[1]
        
        # Format dataset name grouping
        if dataset == current_dataset:
            dataset_cell = ""
        else:
            dataset_cell = f"\\textbf{{{dataset}}}"
            current_dataset = dataset
            
        # Format model name
        model_cell = f"\\texttt{{{model}}}"
        
        # Rest of columns
        metrics = r[2:]
        metric_str = " & ".join(metrics)
        
        latex.append(f"{dataset_cell} & {model_cell} & {metric_str} \\\\")
        
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table*}")
    
    return "\n".join(latex)


def generate_latex_table_2(headers, rows):
    latex = []
    latex.append(r"\begin{table*}[t]")
    latex.append(r"\centering")
    latex.append(r"\caption{Deep Learning Conformal Calibration Benchmark: LSTM vs. LMDN (Nominal Confidence Level: 90\%)}")
    latex.append(r"\label{tab:deep_benchmark}")
    latex.append(r"\small")
    
    # We have 10 columns
    col_def = "ll" + "r" * 8
    latex.append(rf"\begin{{tabular}}{{{col_def}}}")
    latex.append(r"\toprule")
    
    # Double-row header
    latex.append(r"Dataset & Model & Point & Point & \multicolumn{3}{c}{SCP} & \multicolumn{3}{c}{NSCP} \\")
    latex.append(r" & & RMSE & MAE & Cov. & Width & Late Cov. & Cov. & Width & Late Cov. \\")
    latex.append(r"\midrule")
    
    current_dataset = ""
    for r in rows:
        dataset, model = r[0], r[1]
        
        # Format dataset name grouping
        if dataset == current_dataset:
            dataset_cell = ""
        else:
            dataset_cell = f"\\textbf{{{dataset}}}"
            current_dataset = dataset
            
        # Format model name (mark Ours in bold)
        if "Ours" in model:
            model_cell = r"\textbf{LMDN (Ours)}"
        else:
            model_cell = r"LSTM (Baseline)"
        
        metrics = r[2:]
        metric_str = " & ".join(metrics)
        
        latex.append(f"{dataset_cell} & {model_cell} & {metric_str} \\\\")
        
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table*}")
    
    return "\n".join(latex)


def main():
    print("Parsing Conformal Prediction Experimental Results...")
    headers1, rows1 = parse_md_table('log/cp_experiments_results.md')
    latex_table_1 = generate_latex_table_1(headers1, rows1)
    
    print("Parsing LMDN vs. LSTM Conformal Prediction Benchmark...")
    headers2, rows2 = parse_md_table('log/lmdn_experiments_results.md')
    latex_table_2 = generate_latex_table_2(headers2, rows2)
    
    # Write both to log/latex_tables.tex
    os.makedirs('log', exist_ok=True)
    with open('log/latex_tables.tex', 'w') as f:
        f.write("% ==========================================================\n")
        f.write("% TABLE 1: MAIN BENCHMARK (RIDGE, RF)\n")
        f.write("% ==========================================================\n\n")
        f.write(latex_table_1)
        f.write("\n\n\n")
        f.write("% ==========================================================\n")
        f.write("% TABLE 2: DEEP LEARNING BENCHMARK (LSTM, LMDN)\n")
        f.write("% ==========================================================\n\n")
        f.write(latex_table_2)
        f.write("\n")
        
    print("\nLaTeX source code successfully generated and saved to log/latex_tables.tex")
    
    print("\nTABLE 1 (LaTeX Preview):\n")
    print(latex_table_1)
    print("\nTABLE 2 (LaTeX Preview):\n")
    print(latex_table_2)


if __name__ == '__main__':
    main()
