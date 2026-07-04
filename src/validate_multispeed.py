"""
validate_multispeed.py
---------------------------
Generate multi-speed validation tables and plots for a specific design (e.g., knee_point).

INPUT:
- CFD excel dataset for validation (must contain V_kmh, h_mm, alpha_deg, Cd, Cl, Cm_pitch).
- Model files: model_Cd.joblib, model_Cl.joblib, model_Cm_pitch.joblib

OUTPUT (in multispeed_outputs):
- Knee_MultiSpeed_Validation.xlsx (CFD vs GPR with errors)
- Cd_vs_V.png, Cl_vs_V.png, Cm_vs_V.png (Surrogate curve + CFD markers)
- Cm_constraint_check.csv (Robust constraint check)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

NEEDED_CFD = ["V_kmh", "h_mm", "alpha_deg", "Cd", "Cl", "Cm_pitch"]

def find_header_row(raw: pd.DataFrame, key_a="v_kmh", key_b="alpha"):
    """Find row index that contains key_a and key_b in same row."""
    for i in range(min(40, len(raw))):
        row = raw.iloc[i].tolist()
        row_str = ["" if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x) for x in row]
        low = [s.lower().replace(" ", "") for s in row_str]
        if any(key_a in s for s in low) and any(key_b in s for s in low):
            return i
    return 0

def read_cfd_excel(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None)
    hrow = find_header_row(raw)
    header = raw.iloc[hrow].tolist()
    df = raw.iloc[hrow + 1:].copy()
    df.columns = [str(c).strip() for c in header]

    def norm(s): 
        return str(s).lower().replace(" ", "").replace("-", "_")

    cols = {c: norm(c) for c in df.columns}

    rename = {}
    for c, cn in cols.items():
        if cn in ["v_kmh", "v(km/h)", "v_km_h", "vkmh"]:
            rename[c] = "V_kmh"
        elif cn in ["h_mm", "h(mm)", "hmm", "groundclearance", "gc_mm"]:
            rename[c] = "h_mm"
        elif cn in ["alpha_deg", "alpha(deg)", "alphadeg", "noseangle", "angle_deg"]:
            rename[c] = "alpha_deg"
        elif cn in ["cd", "c_d"]:
            rename[c] = "Cd"
        elif cn in ["cl", "c_l"]:
            rename[c] = "Cl"
        elif cn in ["cm_pitch", "cm", "cmpitch", "c_m_pitch"]:
            rename[c] = "Cm_pitch"

    df = df.rename(columns=rename)
    missing = [c for c in NEEDED_CFD if c not in df.columns]
    if missing:
        raise ValueError(f"Missing CFD columns: {missing}\nPlease match header to: {NEEDED_CFD}")

    df = df[NEEDED_CFD].copy()
    for c in NEEDED_CFD:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=NEEDED_CFD).reset_index(drop=True)
    return df

def load_bundle(path: Path):
    obj = joblib.load(path)
    if isinstance(obj, dict) and "model" in obj:
        model = obj["model"]
        scaler = obj.get("scaler", None)
        feats = obj.get("feature_names", ["V_kmh", "h_mm", "alpha_deg"])
        return model, scaler, feats
    elif isinstance(obj, dict) and "gpr" in obj:
        model = obj["gpr"]
        scaler = obj.get("scaler", None)
        feats = obj.get("features", ["V_kmh", "h_mm", "alpha_deg"])
        return model, scaler, feats
    return obj, None, ["V_kmh", "h_mm", "alpha_deg"]

def predict_with_bundle(model, scaler, feats, Xdf: pd.DataFrame):
    X = Xdf[feats].to_numpy(dtype=float)
    if scaler is not None:
        X = scaler.transform(X)
    try:
        y_mean, y_std = model.predict(X, return_std=True)
        return y_mean, y_std
    except TypeError:
        y_mean = model.predict(X)
        y_std = np.full_like(y_mean, np.nan, dtype=float)
        return y_mean, y_std

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfd", type=str, default="../data/Knee_MultiSpeed_Validation.xlsx", help="Validation CFD excel file.")
    parser.add_argument("--modeldir", type=str, default="../data/gpr_models", help="Directory containing .joblib models.")
    parser.add_argument("--outdir", type=str, default="../data/multispeed_outputs", help="Output directory.")
    parser.add_argument("--cm_bound", type=float, default=0.231, help="Pitching moment constraint threshold.")
    parser.add_argument("--k_sigma", type=float, default=2.0, help="Standard deviation multiplier for robust constraint.")
    args = parser.parse_args()

    model_dir = Path(args.modeldir).resolve()
    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    cfd_path = Path(args.cfd).expanduser().resolve()
    if not cfd_path.exists():
        raise FileNotFoundError(f"CFD validation file not found: {cfd_path}")

    df_cfd = read_cfd_excel(cfd_path)

    # Load models
    m_cd, s_cd, f_cd = load_bundle(model_dir / "model_Cd.joblib")
    m_cl, s_cl, f_cl = load_bundle(model_dir / "model_Cl.joblib")
    m_cm, s_cm, f_cm = load_bundle(model_dir / "model_Cm_pitch.joblib")

    Xdf = df_cfd[["V_kmh", "h_mm", "alpha_deg"]].copy()

    cd_mean, cd_std = predict_with_bundle(m_cd, s_cd, f_cd, Xdf)
    cl_mean, cl_std = predict_with_bundle(m_cl, s_cl, f_cl, Xdf)
    cm_mean, cm_std = predict_with_bundle(m_cm, s_cm, f_cm, Xdf)

    out = df_cfd.copy()
    out["Cd_pred"] = cd_mean
    out["Cl_pred"] = cl_mean
    out["Cm_pitch_pred"] = cm_mean
    out["Cd_std"] = cd_std
    out["Cl_std"] = cl_std
    out["Cm_pitch_std"] = cm_std

    for var in ["Cd", "Cl", "Cm_pitch"]:
        out[f"{var}_err"] = out[var] - out[f"{var}_pred"]
        out[f"{var}_abs_err"] = out[f"{var}_err"].abs()
        out[f"{var}_rel_err_%"] = out[f"{var}_abs_err"] / (out[var].abs() + 1e-12) * 100.0

    out["Cm_pass_CFD"] = out["Cm_pitch"] <= args.cm_bound
    out["Cm_pass_robust_pred"] = (out["Cm_pitch_pred"] + args.k_sigma * out["Cm_pitch_std"]) <= args.cm_bound

    out.to_excel(out_dir / "Knee_MultiSpeed_Validation.xlsx", index=False)
    out.to_csv(out_dir / "Knee_MultiSpeed_Validation.csv", index=False)

    out[["V_kmh","h_mm","alpha_deg","Cm_pitch","Cm_pitch_pred","Cm_pitch_std","Cm_pass_CFD","Cm_pass_robust_pred"]]\
        .to_csv(out_dir / "Cm_constraint_check.csv", index=False)

    h0 = float(out["h_mm"].median())
    a0 = float(out["alpha_deg"].median())
    Vmin, Vmax = float(out["V_kmh"].min()), float(out["V_kmh"].max())
    
    if Vmin == Vmax:
        Vmin, Vmax = 40.0, 90.0

    Vgrid = np.linspace(Vmin, Vmax, 120)
    grid = pd.DataFrame({"V_kmh": Vgrid, "h_mm": h0, "alpha_deg": a0})

    cd_g, cd_s = predict_with_bundle(m_cd, s_cd, f_cd, grid)
    cl_g, cl_s = predict_with_bundle(m_cl, s_cl, f_cl, grid)
    cm_g, cm_s = predict_with_bundle(m_cm, s_cm, f_cm, grid)

    def plot_one(yname, ygrid, ystd, ycf, fname, bound=None):
        plt.figure()
        plt.plot(Vgrid, ygrid, label="GPR Prediction")
        if np.isfinite(ystd).all():
            plt.fill_between(Vgrid, ygrid - 2*ystd, ygrid + 2*ystd, alpha=0.2, label="95% Confidence")
        plt.scatter(out["V_kmh"], ycf, s=60, marker="D", color="red", label="CFD Truth")
        if bound is not None:
            plt.axhline(bound, linestyle="--", color="black", label="Constraint")
        plt.xlabel("Speed (km/h)")
        plt.ylabel(yname)
        plt.title(f"{yname} vs Speed (h={h0:.1f} mm, α={a0:.3f}°)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=240)
        plt.close()

    plot_one("Cd", cd_g, cd_s, out["Cd"], "Cd_vs_V.png")
    plot_one("Cl", cl_g, cl_s, out["Cl"], "Cl_vs_V.png")
    plot_one("Cm_pitch", cm_g, cm_s, out["Cm_pitch"], "Cm_vs_V.png", bound=args.cm_bound)

    print("\nSaved Validation Outputs to:", out_dir)

if __name__ == "__main__":
    main()
