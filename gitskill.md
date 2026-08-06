---
mode: agent
description: Guidelines for clean, pre-publication, and selective codebase publishing to GitHub for the Battery RUL Conformal Prediction project
---

# Skill: Codebase Publishing to GitHub (Selective & Clean Releases)

This skill describes how to selectively publish the Battery remaining useful life (RUL) conformal prediction codebase to GitHub, adhering to privacy protocols for pre-publication manuscripts.

Use this skill when uploading results or code to the GitHub repository for the battery RUL project.

---

## ⚡ Core Protocols & Safety Checks

### 1. Pre-Publication Privacy Rules (CRITICAL)
- **Confirm Release Scope**: Since the manuscript is currently under review/submission, we follow the **restricted pre-publication upload protocol**.
- **Sensitive Data Exclusion**: Never upload raw/processed dataset caches (`cache/`), model checkpoints (`checkpoints/*.ckpt`, `checkpoints/*.pkl`), local environment folders (`workspaces_temp/`), or SLURM output logs (`log/`).
- **Identity check**:
  ```bash
  ssh -T git@github.com
  ```
  Expected output: *Hi Leminhhuy2386! You've successfully authenticated...*

### 2. Clean Working Directory Separation
Do not push from the main active research directory to prevent committing experimental code or binary data.
1. Create a clean repository directory named `BatteryML_CP` in the parent folder.
2. Copy only the core source scripts, configurations, and documentation.
3. Initialize Git and push from the clean directory.

---

## 🛠️ Step-by-Step Publishing Workflow

### Part 1: Separate Directory & Copy
From the parent directory `/work/huy.leminh/code/Dr.Huy/AI Battery/`:

```bash
# Create the target public repository folder
mkdir -p BatteryML_CP_Clean

# Copy core Python scripts
cp BatteryML_CP/train.py BatteryML_CP_Clean/
cp BatteryML_CP/train_ensemble.py BatteryML_CP_Clean/
cp BatteryML_CP/evaluation.py BatteryML_CP_Clean/
cp BatteryML_CP/evaluate_uncertainty.py BatteryML_CP_Clean/
cp BatteryML_CP/main.py BatteryML_CP_Clean/
cp BatteryML_CP/generate_latex_tables.py BatteryML_CP_Clean/
cp BatteryML_CP/conformal_prediction_experiment.py BatteryML_CP_Clean/

# Copy configuration folder structures
mkdir -p BatteryML_CP_Clean/configs/baselines/nn_models/lmdn
mkdir -p BatteryML_CP_Clean/configs/baselines/sklearn/variance_model
cp BatteryML_CP/configs/baselines/nn_models/lmdn/*.yaml BatteryML_CP_Clean/configs/baselines/nn_models/lmdn/
cp BatteryML_CP/configs/baselines/sklearn/variance_model/*.yaml BatteryML_CP_Clean/configs/baselines/sklearn/variance_model/

# Copy documentation
cp BatteryML_CP/summary.md BatteryML_CP_Clean/README.md
cp BatteryML_CP/gitskill.md BatteryML_CP_Clean/
cp BatteryML_CP/hpcskill.md BatteryML_CP_Clean/
```

### Part 2: Create a Minimal `.gitignore`
Write a `.gitignore` to the `BatteryML_CP_Clean` directory:
```text
__pycache__/
*.py[cod]
*$py.class
.DS_Store
checkpoints/
workspaces_temp/
log/
cache/
figures/
figures_data/
paper/
*.pdf
*.png
```

### Part 3: Git Initialization & Initial Push
Execute the following commands in the clean folder:

```bash
cd BatteryML_CP_Clean
git init
git checkout -b main

# Add the SSH remote url for Leminhhuy2386
git remote add origin git@github.com:Leminhhuy2386/BatteryML_CP.git

# Stage and verify
git add .
git status

# Commit and push
git commit -m "Initial commit: clean codebase for battery RUL conformal prediction"
git push -u origin main
```

---

## 📊 Summary of Upload Rules

| Target Scope | Allowed Files | Excluded Files |
| :--- | :--- | :--- |
| **Pre-Publication Clean Code** | `train.py`, `train_ensemble.py`, `evaluation.py`, `evaluate_uncertainty.py`, `main.py`, `generate_latex_tables.py`, config `.yaml` files, `README.md` | `checkpoints/`, `cache/`, `workspaces_temp/`, `log/`, `figures/`, `paper/`, Slurm output `.out` logs |
