"""
train_gpr.py
--------------------------------
Train & evaluate GPR (Kriging) surrogate models for go-kart CFD data.

Expected columns in the input Excel file (one row per case):
  Features : V_kmh, h_mm, alpha_deg
  Targets  : Cd, Cl, Cm_pitch
  Filter   : Residuals_ok(Y/N)  -> keep only "Y"

Outputs (created in the specified output directory):
  - gpr_loocv_metrics.csv
  - model_Cd.joblib, model_Cl.joblib, model_Cm_pitch.joblib
  - parity_loocv_<target>_<kernel>.png
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C

# ============ Config ============
FEATURES = ["V_kmh", "h_mm", "alpha_deg"]
TARGETS = ["Cd", "Cl", "Cm_pitch"]

LENGTH_BOUNDS = (1e-2, 1e3)
NOISE_BOUNDS = (1e-10, 1e-1)

N_RESTARTS_LOOCV = 10
N_RESTARTS_FINAL = 25

def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns in dataset: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

def parity_plot(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_png: Path) -> None:
    plt.figure()
    plt.scatter(y_true, y_pred)
    mn = float(min(np.min(y_true), np.min(y_pred)))
    mx = float(max(np.max(y_true), np.max(y_pred)))
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("CFD (True)")
    plt.ylabel("GPR (Predicted)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

def loocv_eval(X: np.ndarray, y: np.ndarray, kernel, n_restarts: int = 10):
    """
    Leave-One-Out Cross-Validation evaluation.
    """
    loo = LeaveOneOut()
    y_true, y_pred, y_std = [], [], []

    for tr, te in loo.split(X):
        Xtr, Xte = X[tr], X[te]
        ytr = y[tr]                 
        yte = y[te].item()          

        scaler = StandardScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr)
        Xte_s = scaler.transform(Xte)

        gpr = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=n_restarts,
            random_state=0,
        )
        gpr.fit(Xtr_s, ytr)

        mu, std = gpr.predict(Xte_s, return_std=True)
        mu = mu.item()
        std = std.item()

        y_true.append(float(yte))
        y_pred.append(float(mu))
        y_std.append(float(std))

    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    y_std = np.array(y_std, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))

    lower = y_pred - 1.96 * y_std
    upper = y_pred + 1.96 * y_std
    coverage95 = float(np.mean((y_true >= lower) & (y_true <= upper)))

    return mae, rmse, r2, coverage95, y_true, y_pred

def main():
    parser = argparse.ArgumentParser(description="Train GPR Surrogate Models.")
    parser.add_argument("--input", type=str, default="../data/HASIL_SIMULASI_train_validate.xlsx", help="Path to simulation dataset.")
    parser.add_argument("--outdir", type=str, default="../data/gpr_models", help="Output directory for models and metrics.")
    args = parser.parse_args()

    excel_path = Path(args.input)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not excel_path.exists():
        raise FileNotFoundError(f"Dataset not found: {excel_path}")

    print(f"Loading dataset from {excel_path}...")
    df = pd.read_excel(excel_path)
    _require_columns(df, FEATURES + TARGETS + ["Residuals_ok(Y/N)"])

    if "case_id" in df.columns:
        df = df[df["case_id"].notna()].copy()

    df = df[df["Residuals_ok(Y/N)"].astype(str).str.upper().str.strip() == "Y"].copy()

    if len(df) < 5:
        raise ValueError(f"Too few valid rows after filtering Residuals_ok=Y. Rows={len(df)}")

    X = df[FEATURES].astype(float).to_numpy()

    kernel_rbf = (
        C(1.0, (1e-3, 1e3))
        * RBF([1, 1, 1], LENGTH_BOUNDS)
        + WhiteKernel(1e-5, NOISE_BOUNDS)
    )
    kernel_matern = (
        C(1.0, (1e-3, 1e3))
        * Matern([1, 1, 1], LENGTH_BOUNDS, nu=2.5)
        + WhiteKernel(1e-5, NOISE_BOUNDS)
    )
    kernel_candidates = {"RBF": kernel_rbf, "Matern_2.5": kernel_matern}

    metrics_rows = []

    for t in TARGETS:
        print(f"\nTraining models for target: {t}")
        y = df[t].astype(float).to_numpy().ravel()
        best = None
        
        for kname, kern in kernel_candidates.items():
            print(f" - Evaluating kernel: {kname} via LOOCV...")
            mae, rmse, r2, cov95, y_true, y_pred = loocv_eval(
                X, y, kern, n_restarts=N_RESTARTS_LOOCV
            )
            metrics_rows.append([t, kname, mae, rmse, r2, cov95])

            parity_plot(
                y_true,
                y_pred,
                f"Parity LOOCV {t} ({kname})",
                out_dir / f"parity_loocv_{t}_{kname}.png",
            )

            if (best is None) or (rmse < best["rmse"]):
                best = {"kernel_name": kname, "kernel": kern, "rmse": rmse}

        print(f" -> Best kernel for {t}: {best['kernel_name']}")
        
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)

        gpr_final = GaussianProcessRegressor(
            kernel=best["kernel"],
            normalize_y=True,
            n_restarts_optimizer=N_RESTARTS_FINAL,
            random_state=0,
        )
        gpr_final.fit(Xs, y)

        bundle = {
            "scaler": scaler,
            "gpr": gpr_final,
            "features": FEATURES,
            "target": t,
            "best_kernel": best["kernel_name"],
            "kernel_optimized": str(gpr_final.kernel_),
            "n_samples": int(len(df)),
        }
        joblib.dump(bundle, out_dir / f"model_{t}.joblib")

    metrics_df = pd.DataFrame(
        metrics_rows, columns=["target", "kernel", "MAE", "RMSE", "R2", "Coverage95"]
    )
    metrics_df.to_csv(out_dir / "gpr_loocv_metrics.csv", index=False)

    print("\n=== LOOCV Metrics (sorted by target, RMSE) ===")
    print(metrics_df.sort_values(["target", "RMSE"]).to_string(index=False))
    print("\nSaved models and metrics to:", out_dir)

if __name__ == "__main__":
    main()
