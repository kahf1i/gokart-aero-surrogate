"""
pareto_optimizer.py
--------------------------------
Build Pareto Front (min Cd & min Cl) with Cm_pitch constraint using trained GPR surrogate models.

Expected files in the specified model directory:
  - model_Cd.joblib
  - model_Cl.joblib
  - model_Cm_pitch.joblib

Outputs:
  - evaluated_points_V<...>.csv      (all sampled points with predictions + std)
  - pareto_points_V<...>.csv         (non-dominated set)
  - candidates_for_CFD_V<...>.csv    (min Cd, min Cl, knee)
  - pareto_front_V<...>.png
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import matplotlib.pyplot as plt

# =========================
# DEFAULT SETTINGS
# =========================
V_FIXED = 65.0            # km/h
GRID_N_H = 220            # resolution in h direction
GRID_N_A = 220            # resolution in alpha direction

def load_bundle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)

def predict_bundle(bundle, X):
    scaler = bundle["scaler"]
    gpr = bundle["gpr"]
    Xs = scaler.transform(X)
    mu, std = gpr.predict(Xs, return_std=True)
    return mu.astype(float), std.astype(float)

def pareto_front_min2d(Cd, Cl):
    """
    Fast Pareto extraction for minimizing (Cd, Cl).
    Returns boolean mask of non-dominated points.
    """
    idx = np.argsort(Cd)  # ascending Cd
    best_cl = np.inf
    keep = np.zeros_like(Cd, dtype=bool)

    for i in idx:
        if Cl[i] < best_cl:
            keep[i] = True
            best_cl = Cl[i]
    return keep

def pick_candidates(df_pareto):
    """
    Return 3 candidates:
    - min Cd
    - min Cl
    - knee point (min distance to ideal after normalization)
    """
    cand_min_cd = df_pareto.loc[df_pareto["Cd_pred"].idxmin()]
    cand_min_cl = df_pareto.loc[df_pareto["Cl_pred"].idxmin()]

    # Knee: normalize to [0,1]
    Cd = df_pareto["Cd_pred"].to_numpy()
    Cl = df_pareto["Cl_pred"].to_numpy()
    Cd_n = (Cd - Cd.min()) / (Cd.max() - Cd.min() + 1e-12)
    Cl_n = (Cl - Cl.min()) / (Cl.max() - Cl.min() + 1e-12)
    dist = np.sqrt(Cd_n**2 + Cl_n**2)  # ideal at (0,0)
    cand_knee = df_pareto.iloc[int(np.argmin(dist))]

    return cand_min_cd, cand_min_cl, cand_knee

def main():
    parser = argparse.ArgumentParser(description="Build Pareto Front using GPR Surrogates.")
    parser.add_argument("--input", type=str, default="../data/HASIL_SIMULASI_train_validate.xlsx", help="Original dataset for deriving bounds.")
    parser.add_argument("--modeldir", type=str, default="../data/gpr_models", help="Directory containing .joblib models.")
    parser.add_argument("--outdir", type=str, default="../data/pareto_outputs", help="Output directory for pareto data.")
    parser.add_argument("--v_fixed", type=float, default=V_FIXED, help="Fixed speed in km/h.")
    parser.add_argument("--cm_max", type=float, default=None, help="Max allowed Cm_pitch. If None, uses mean + 1 std from data.")
    args = parser.parse_args()

    excel_path = Path(args.input)
    model_dir = Path(args.modeldir)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    # Load CFD dataset for bounds
    df = pd.read_excel(excel_path)
    if "case_id" in df.columns:
        df = df[df["case_id"].notna()].copy()
    df = df[df["Residuals_ok(Y/N)"].astype(str).str.upper().str.strip() == "Y"].copy()

    h_min, h_max = float(df["h_mm"].min()), float(df["h_mm"].max())
    a_min, a_max = float(df["alpha_deg"].min()), float(df["alpha_deg"].max())

    cm_mean = float(df["Cm_pitch"].mean())
    cm_std = float(df["Cm_pitch"].std())
    cm_max = args.cm_max if args.cm_max is not None else (cm_mean + 1.0 * cm_std)

    print(f"Using bounds: h=[{h_min}, {h_max}] mm, alpha=[{a_min}, {a_max}] deg, V_FIXED={args.v_fixed} km/h")
    print(f"Using Cm_pitch constraint: Cm_pitch <= {cm_max:.5f} (dataset mean={cm_mean:.5f}, std={cm_std:.5f})")

    # Load models
    b_cd = load_bundle(model_dir / "model_Cd.joblib")
    b_cl = load_bundle(model_dir / "model_Cl.joblib")
    b_cm = load_bundle(model_dir / "model_Cm_pitch.joblib")

    # Sampling grid
    hs = np.linspace(h_min, h_max, GRID_N_H)
    alphas = np.linspace(a_min, a_max, GRID_N_A)
    HH, AA = np.meshgrid(hs, alphas)

    X = np.zeros((HH.size, 3), dtype=float)
    X[:, 0] = args.v_fixed
    X[:, 1] = HH.ravel()
    X[:, 2] = AA.ravel()

    # Predict
    Cd_mu, Cd_std = predict_bundle(b_cd, X)
    Cl_mu, Cl_std = predict_bundle(b_cl, X)
    Cm_mu, Cm_std = predict_bundle(b_cm, X)

    out = pd.DataFrame({
        "V_kmh": X[:, 0],
        "h_mm": X[:, 1],
        "alpha_deg": X[:, 2],
        "Cd_pred": Cd_mu,
        "Cd_std": Cd_std,
        "Cl_pred": Cl_mu,
        "Cl_std": Cl_std,
        "Cm_pitch_pred": Cm_mu,
        "Cm_pitch_std": Cm_std,
    })

    # Apply constraints
    mask = out["Cm_pitch_pred"] <= cm_max
    feasible = out[mask].reset_index(drop=True)
    if len(feasible) == 0:
        raise RuntimeError("No feasible points after applying Cm_pitch constraint. Relax constraints.")

    # Pareto
    keep = pareto_front_min2d(feasible["Cd_pred"].to_numpy(), feasible["Cl_pred"].to_numpy())
    pareto = feasible[keep].sort_values(["Cd_pred", "Cl_pred"]).reset_index(drop=True)

    # Candidates
    c1, c2, c3 = pick_candidates(pareto)
    cands = pd.DataFrame([c1, c2, c3])
    cands.insert(0, "candidate_type", ["min_Cd", "min_Cl", "knee_point"])

    # Save outputs
    tag = f"V{args.v_fixed:.1f}".replace(".", "p")
    feasible_path = out_dir / f"evaluated_points_{tag}.csv"
    pareto_path = out_dir / f"pareto_points_{tag}.csv"
    cands_path = out_dir / f"candidates_for_CFD_{tag}.csv"

    feasible.to_csv(feasible_path, index=False)
    pareto.to_csv(pareto_path, index=False)
    cands.to_csv(cands_path, index=False)

    # Plot Pareto front
    plt.figure()
    plt.scatter(feasible["Cd_pred"], feasible["Cl_pred"], s=8, alpha=0.25, label="Feasible")
    plt.scatter(pareto["Cd_pred"], pareto["Cl_pred"], s=14, label="Pareto")
    plt.scatter(cands["Cd_pred"], cands["Cl_pred"], s=60, marker="X", label="Candidates")
    plt.xlabel("Cd (pred)")
    plt.ylabel("Cl (pred)")
    plt.title(f"Pareto Front (min Cd & min Cl) | V={args.v_fixed} km/h | Cm<= {cm_max:.3f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"pareto_front_{tag}.png", dpi=220)
    plt.close()

    print("\nSaved Outputs:")
    print(" -", feasible_path)
    print(" -", pareto_path)
    print(" -", cands_path)
    print(" -", out_dir / f"pareto_front_{tag}.png")

    print("\n=== Recommended CFD Verification Candidates ===")
    print(cands[["candidate_type","V_kmh","h_mm","alpha_deg","Cd_pred","Cl_pred","Cm_pitch_pred"]].to_string(index=False))

if __name__ == "__main__":
    main()
