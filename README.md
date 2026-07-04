# Gokart Aerodynamics Surrogate Optimization

This repository contains the dataset, surrogate modeling code, and optimization pipeline for multi-objective aerodynamic optimization of a Go-Kart bodywork. This study combines Computational Fluid Dynamics (CFD) with Gaussian Process Regression (GPR/Kriging) to identify optimal aerodynamic configurations subject to rigorous pitching moment (longitudinal stability) constraints.

## Project Overview

High-performance go-karts face complex aerodynamic challenges where reducing drag ($C_d$) often comes at the expense of increased lift ($C_l$) and compromised pitch stability ($C_{m,pitch}$). Simulating every possible design point using 3D CFD is computationally prohibitive.

This project implements a surrogate-based optimization pipeline:
1. **Design of Experiments (DOE):** A Maximin Latin Hypercube Sampling (LHS) script generates a space-filling grid of 25 baseline geometries.
2. **CFD Simulation:** (Performed externally in STAR-CCM+) Steady RANS simulations evaluate the aerodynamic coefficients.
3. **Surrogate Modeling:** Scikit-learn based Gaussian Process Regressors learn the highly non-linear mappings from geometric parameters to $C_d$, $C_l$, and $C_{m,pitch}$.
4. **Pareto Optimization:** A dense design space is evaluated using the GPR models. A pitching moment constraint is enforced, filtering unstable designs, and a non-dominated sorting algorithm extracts the Drag-Lift Pareto front.
5. **Multi-speed Validation:** Optimal candidates (like the knee point) are verified against CFD across different vehicle speeds to ensure robustness.

## Directory Structure

```text
Gokart_Aero_Surrogate/
│
├── src/                      # Python source code
│   ├── doe_generator.py      # Generates Maximin LHS design grid
│   ├── train_gpr.py          # Trains and validates GPR models
│   ├── pareto_optimizer.py   # Extracts constrained Pareto front
│   ├── validate_multispeed.py# Validates specific designs across speeds
│   └── plot_results.py       # Generates publication-ready figures
│
├── data/                     # Datasets and outputs
│   ├── HASIL_SIMULASI_train_validate.xlsx # Raw CFD results dataset
│   └── gpr_models/           # Saved .joblib model bundles (Generated)
│
├── cad/                      # Example 3D CAD geometries (.x_t)
│
├── docs/                     # Methodology and CFD setup documentation
│   └── CFD_Simulation_Guide.md
│
├── figures/                  # Generated plots and visualizations
│
├── README.md
└── requirements.txt
```

## Installation

Ensure you have Python 3.9+ installed. Clone this repository and install the required dependencies:

```bash
git clone https://github.com/your-username/Gokart_Aero_Surrogate.git
cd Gokart_Aero_Surrogate
pip install -r requirements.txt
```

## Usage Pipeline

All scripts should be executed from within the `src/` directory.

### 1. (Optional) Generate DOE Grid
If you wish to generate a new Latin Hypercube sampling grid:
```bash
cd src
python doe_generator.py --nsamples 25
```

### 2. Train Surrogate Models
Train the Gaussian Process Regression models on the provided CFD dataset. This script performs Leave-One-Out Cross-Validation (LOOCV) to select the best kernel (RBF vs Matérn) and saves the `.joblib` models.
```bash
python train_gpr.py
```

### 3. Build Pareto Front
Evaluate a dense meshgrid of parameters using the trained surrogates, apply the robust pitching moment constraint, and extract the Drag-Lift Pareto front.
```bash
python pareto_optimizer.py --v_fixed 65.0
```

### 4. Multi-Speed Validation
Validate the robustness of the optimal knee-point design across different speeds against ground-truth CFD data.
```bash
python validate_multispeed.py
```

### 5. Generate Figures
Produce all LOOCV parity plots, residual histograms, uncertainty slices, and the final Pareto overlay for publication.
```bash
python plot_results.py
```

## CFD Simulation

Due to GitHub's file size limits, the massive STAR-CCM+ `.sim` files (>200 MB each) are not hosted here. Instead, we provide:
- The base geometry files in `cad/`
- A comprehensive setup guide in `docs/CFD_Simulation_Guide.md` detailing the mesh, boundary conditions, turbulence models, and domain size required to reproduce the dataset.

## Citation

If you use this code or dataset in your research, please cite the associated publication:
*(Citation details pending)*
