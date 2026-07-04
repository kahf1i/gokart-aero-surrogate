"""
plot_results.py
----------------
Generate a final "paper-ready" figure package for the surrogate study.

Outputs:
- Parity LOOCV (Cd, Cl, Cm_pitch) [best kernel auto-selected]
- Residual histogram + residual vs predicted
- Uncertainty slice @ fixed V [std heatmap]
- Final Pareto overlay (surrogate feasible + pareto front + verification CFD points)
- Knee multi-speed validation plots (Cd/Cl/Cm vs V)
"""

from pathlib import Path
import argparse
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def pick_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found. Available: {df.columns.tolist()}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainval", type=str, default="../data/HASIL_SIMULASI_train_validate.xlsx", help="Original dataset")
    parser.add_argument("--pareto_eval", type=str, default="../data/pareto_outputs/evaluated_points_V65p0.csv", help="Evaluated points from pareto_optimizer")
    parser.add_argument("--pareto_points", type=str, default="../data/pareto_outputs/pareto_points_V65p0.csv", help="Pareto non-dominated points")
    parser.add_argument("--pareto_verif", type=str, default="../data/Tabel_Verifikasi_CFD_vs_GPR_Pareto6.xlsx", help="CFD verification points")
    parser.add_argument("--knee_multispeed", type=str, default="../data/Knee_MultiSpeed_Validation.xlsx", help="Knee multispeed data")
    parser.add_argument("--outdir", type=str, default="../figures", help="Output directory for figures")
    parser.add_argument("--V_fixed", type=float, default=65.0, help="Fixed velocity used in Pareto evaluation")
    parser.add_argument("--cm_bound", type=float, default=0.231, help="Pitching moment constraint")
    parser.add_argument("--k_sigma", type=float, default=2.0, help="Constraint robustness multiplier")
    args = parser.parse_args()

    out_root = Path(args.outdir)
    (out_root / "loocv").mkdir(parents=True, exist_ok=True)
    (out_root / "residuals").mkdir(parents=True, exist_ok=True)
    (out_root / "uncertainty").mkdir(parents=True, exist_ok=True)
    (out_root / "pareto").mkdir(parents=True, exist_ok=True)
    (out_root / "multispeed_knee").mkdir(parents=True, exist_ok=True)
    
    # Tables path
    tab_dir = out_root.parent / "data" / "metrics"
    tab_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {args.trainval}...")
    train = pd.read_excel(args.trainval, sheet_name="train")

    V_col = pick_col(train, ["V_kmh", "V", "speed_kmh"])
    h_col = pick_col(train, ["h_mm", "h", "ground_clearance_mm"])
    a_col = pick_col(train, ["alpha_deg", "alpha", "nose_angle_deg"])

    targets = {
        "Cd": pick_col(train, ["Cd", "cd"]),
        "Cl": pick_col(train, ["Cl", "cl"]),
        "Cm_pitch": pick_col(train, ["Cm_pitch", "Cm", "cm_pitch", "CmPitch"]),
    }

    # ----- LOOCV GPR -----
    from sklearn.model_selection import LeaveOneOut
    from sklearn.preprocessing import StandardScaler
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    X_all = train[[V_col, h_col, a_col]].to_numpy(dtype=float)
    n_features = X_all.shape[1]

    kernels = {
        "RBF": C(1.0, (1e-2, 1e2)) * RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e2))
               + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1)),
        "Matern_2.5": C(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(n_features), nu=2.5, length_scale_bounds=(1e-2, 1e2))
               + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1)),
    }

    def loocv(y_all: np.ndarray, kernel_obj, k_sigma: float):
        loo = LeaveOneOut()
        y_true, y_pred, y_std = [], [], []
        for tr_idx, te_idx in loo.split(X_all):
            X_tr, X_te = X_all[tr_idx], X_all[te_idx]
            y_tr, y_te = y_all[tr_idx], y_all[te_idx]

            xsc = StandardScaler()
            X_tr_s = xsc.fit_transform(X_tr)
            X_te_s = xsc.transform(X_te)

            gpr = GaussianProcessRegressor(
                kernel=kernel_obj,
                normalize_y=True,
                n_restarts_optimizer=5,
                random_state=0,
            )
            gpr.fit(X_tr_s, y_tr)
            mu, std = gpr.predict(X_te_s, return_std=True)
            y_true.append(float(y_te))
            y_pred.append(float(mu))
            y_std.append(float(std))

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_std  = np.array(y_std)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        cov2 = np.mean((y_true >= y_pred - k_sigma*y_std) & (y_true <= y_pred + k_sigma*y_std))
        return y_true, y_pred, y_std, {"MAE": mae, "RMSE": rmse, "R2": r2, "Coverage": cov2}

    metrics_rows = []
    best_full_models = {}

    print("Running LOOCV metrics evaluation...")
    for tname, tcol in targets.items():
        y_all = train[tcol].to_numpy(dtype=float)

        per_kernel = {}
        for kname, kobj in kernels.items():
            y_true, y_pred, y_std, met = loocv(y_all, kobj, args.k_sigma)
            per_kernel[kname] = (y_true, y_pred, y_std, met)
            metrics_rows.append({"target": tname, "kernel": kname, **met})

        best_k = min(per_kernel.keys(), key=lambda kk: per_kernel[kk][3]["RMSE"])
        y_true, y_pred, y_std, met = per_kernel[best_k]

        # Parity Plot
        plt.figure(figsize=(7, 6), dpi=180)
        plt.scatter(y_true, y_pred, alpha=0.9)
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        plt.plot([lo, hi], [lo, hi])
        plt.xlabel("CFD (True)")
        plt.ylabel("GPR (LOOCV Predicted)")
        plt.title(f"Parity LOOCV {tname} (Best={best_k})\nRMSE={met['RMSE']:.4g}, R²={met['R2']:.3f}, cov(±{args.k_sigma:.1f}σ)={met['Coverage']:.2f}")
        plt.tight_layout()
        plt.savefig(out_root / "loocv" / f"parity_loocv_{tname}_best.png")
        plt.close()

        # Residuals Plot
        resid = y_true - y_pred
        plt.figure(figsize=(7, 5), dpi=180)
        plt.hist(resid, bins=10)
        plt.xlabel("Residual (CFD - Predicted)")
        plt.ylabel("Count")
        plt.title(f"Residual Histogram - {tname} (LOOCV, {best_k})")
        plt.tight_layout()
        plt.savefig(out_root / "residuals" / f"residual_hist_{tname}.png")
        plt.close()

        plt.figure(figsize=(7, 5), dpi=180)
        plt.scatter(y_pred, resid, alpha=0.9)
        plt.axhline(0.0)
        plt.xlabel("Predicted")
        plt.ylabel("Residual (CFD - Predicted)")
        plt.title(f"Residual vs Predicted - {tname} (LOOCV, {best_k})")
        plt.tight_layout()
        plt.savefig(out_root / "residuals" / f"residual_vs_pred_{tname}.png")
        plt.close()

        # Fit full model for uncertainty slice
        xsc = StandardScaler()
        Xs = xsc.fit_transform(X_all)
        gpr_full = GaussianProcessRegressor(
            kernel=kernels[best_k],
            normalize_y=True,
            n_restarts_optimizer=10,
            random_state=0,
        )
        gpr_full.fit(Xs, y_all)
        best_full_models[tname] = (xsc, gpr_full)

    pd.DataFrame(metrics_rows).to_csv(tab_dir / "loocv_metrics.csv", index=False)

    # ----- Uncertainty slice @ fixed V -----
    print(f"Generating uncertainty slice for V={args.V_fixed}...")
    h_min, h_max = float(train[h_col].min()), float(train[h_col].max())
    a_min, a_max = float(train[a_col].min()), float(train[a_col].max())
    h_grid = np.linspace(h_min, h_max, 80)
    a_grid = np.linspace(a_min, a_max, 80)
    HH, AA = np.meshgrid(h_grid, a_grid)
    Xg = np.column_stack([np.full(HH.size, args.V_fixed), HH.ravel(), AA.ravel()])

    for tname, (xsc, mdl) in best_full_models.items():
        Xg_s = xsc.transform(Xg)
        _, std = mdl.predict(Xg_s, return_std=True)
        std_grid = std.reshape(HH.shape)
        plt.figure(figsize=(7.4, 6), dpi=180)
        im = plt.imshow(std_grid, origin="lower", aspect="auto",
                        extent=[h_min, h_max, a_min, a_max])
        plt.xlabel(h_col)
        plt.ylabel(a_col)
        plt.title(f"Uncertainty Slice: {tname} | {V_col}={args.V_fixed} km/h")
        plt.colorbar(im, label="Prediction Std. Dev. (Uncertainty)")
        plt.tight_layout()
        plt.savefig(out_root / "uncertainty" / f"uncertainty_{tname}_slice_V{args.V_fixed:.1f}.png")
        plt.close()

    # ----- Pareto overlay (surrogate + verification points) -----
    print("Generating Pareto overlay...")
    try:
        eval_df = pd.read_csv(args.pareto_eval)
        pf_df = pd.read_csv(args.pareto_points)
        ver = pd.read_excel(args.pareto_verif, sheet_name="verification")

        cm_robust = eval_df["Cm_pitch_pred"] + args.k_sigma * eval_df["Cm_pitch_std"]
        feasible = cm_robust <= args.cm_bound

        cd_cfd = pick_col(ver, ["Cd_CFD", "Cd", "cd_cfd"])
        cl_cfd = pick_col(ver, ["Cl_CFD", "Cl", "cl_cfd"])
        sel_label = pick_col(ver, ["selection_label", "label", "candidate_type"])

        plt.figure(figsize=(8.5, 6.5), dpi=180)
        plt.scatter(eval_df.loc[feasible, "Cd_pred"], eval_df.loc[feasible, "Cl_pred"], s=8, alpha=0.12,
                    label=f"Feasible (Cm+{args.k_sigma:.1f}σ ≤ {args.cm_bound})")
        plt.scatter(pf_df["Cd_pred"], pf_df["Cl_pred"], s=16, alpha=0.9, label="Pareto Front (Surrogate)")
        plt.scatter(ver[cd_cfd], ver[cl_cfd], marker="D", s=90, label="CFD Verification Points")

        if (ver[sel_label] == "knee").any():
            row = ver.loc[ver[sel_label] == "knee"].iloc[0]
            plt.scatter([row[cd_cfd]], [row[cl_cfd]], marker="X", s=160, label="Selected: Knee Point")
        if (ver[sel_label] == "min_cd_safe").any():
            row = ver.loc[ver[sel_label] == "min_cd_safe"].iloc[0]
            plt.scatter([row[cd_cfd]], [row[cl_cfd]], marker="X", s=160, label="Selected: Min Cd (Safe)")

        plt.xlabel("Cd")
        plt.ylabel("Cl")
        plt.title("Final Pareto Overlay (Surrogate vs CFD) | Robust Cm Constraint")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_root / "pareto" / "pareto_final_overlay_surrogate_plus_CFD.png")
        plt.close()
    except Exception as e:
        print(f"Skipping Pareto overlay plot due to missing files: {e}")

    # ----- Knee multi-speed plots -----
    print("Generating Knee multi-speed validation plots...")
    try:
        km = pd.read_excel(args.knee_multispeed, sheet_name="Sheet1")
        if "V_kmh" in km.columns:
            V = km["V_kmh"].to_numpy(dtype=float)

            def plot_ms(y_pred_col, y_std_col, y_cfd_col, ylabel, bound, outname):
                y_pred = km[y_pred_col].to_numpy(dtype=float)
                y_std = km[y_std_col].to_numpy(dtype=float)
                y_cfd = km[y_cfd_col].to_numpy(dtype=float)
                plt.figure(figsize=(7.2, 5.4), dpi=180)
                plt.plot(V, y_pred, marker="o", label="GPR Mean")
                plt.fill_between(V, y_pred - args.k_sigma*y_std, y_pred + args.k_sigma*y_std, alpha=0.2, label=f"±{args.k_sigma:.1f}σ")
                plt.scatter(V, y_cfd, marker="x", s=110, color='red', label="CFD Truth")
                if bound is not None:
                    plt.axhline(bound, linestyle="--", color='black', label=f"Constraint={bound}")
                plt.xlabel("Velocity (km/h)")
                plt.ylabel(ylabel)
                plt.title(f"Knee Multi-Speed Validation: {ylabel} vs Velocity")
                plt.legend()
                plt.tight_layout()
                plt.savefig(out_root / "multispeed_knee" / outname)
                plt.close()

            plot_ms("Cd_pred", "Cd_std", "Cd_CFD", "Cd", None, "knee_Cd_vs_V.png")
            plot_ms("Cl_pred", "Cl_std", "Cl_CFD", "Cl", None, "knee_Cl_vs_V.png")
            plot_ms("Cm_pitch_pred", "Cm_pitch_std", "Cm_pitch_CFD", "Cm_pitch", args.cm_bound, "knee_Cm_pitch_vs_V.png")
            
            km.to_csv(tab_dir / "knee_multispeed_validation_table.csv", index=False)
    except Exception as e:
        print(f"Skipping multispeed plots due to error: {e}")

    print(f"\nDone. Figure outputs saved in: {out_root.resolve()}")

if __name__ == "__main__":
    main()
