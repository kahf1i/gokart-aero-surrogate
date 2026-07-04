import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product
from pathlib import Path

# =========================
# DOE SETTINGS
# =========================
DEFAULT_RANGES = {
    "V_kmh": (40, 90),
    "h_mm": (25, 40),
    "alpha_deg": (20, 30),
}
N_SAMPLES = 25
SEED = 42

def sort_ranges(ranges: dict) -> dict:
    """Ensure ranges are strictly (min, max)."""
    out = {}
    for k, (a, b) in ranges.items():
        lo, hi = (a, b) if a <= b else (b, a)
        out[k] = (int(lo), int(hi))
    return out

def lhs_numpy(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Generate standard Latin Hypercube Sampling in [0, 1]."""
    cut = np.linspace(0.0, 1.0, n + 1)
    a, b = cut[:-1], cut[1:]
    u = rng.random((n, d))
    rdpoints = a[:, None] + u * (b - a)[:, None]
    H = np.empty((n, d), dtype=float)
    for j in range(d):
        order = rng.permutation(n)
        H[:, j] = rdpoints[order, j]
    return H

def min_pairwise_distance(U: np.ndarray) -> float:
    """Calculate minimum pairwise Euclidean distance."""
    D = np.linalg.norm(U[:, None, :] - U[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    return float(np.min(D))

def maximin_lhs(n: int, d: int, seed: int, n_tries: int = 120) -> np.ndarray:
    """Generate Maximin LHS for better space-filling properties."""
    rng = np.random.default_rng(seed)
    best_U, best_score = None, -np.inf
    for _ in range(n_tries):
        U = lhs_numpy(n, d, rng)
        score = min_pairwise_distance(U)
        if score > best_score:
            best_score, best_U = score, U
    return best_U

def map_unit_to_ranges(U: np.ndarray, ranges: dict) -> pd.DataFrame:
    """Map unit hypercube [0, 1] to physical variable ranges."""
    cols = list(ranges.keys())
    df = pd.DataFrame()
    for j, c in enumerate(cols):
        lo, hi = ranges[c]
        df[c] = lo + U[:, j] * (hi - lo)
    return df

def normalize_to_unit(df: pd.DataFrame, ranges: dict) -> np.ndarray:
    """Normalize physical variables back to unit hypercube [0, 1]."""
    cols = list(ranges.keys())
    U = np.zeros((len(df), len(cols)))
    for j, c in enumerate(cols):
        lo, hi = ranges[c]
        x = df[c].to_numpy(dtype=float)
        U[:, j] = (x - lo) / (hi - lo)
    return np.clip(U, 0.0, 1.0)

def build_full_factorial(ranges: dict) -> pd.DataFrame:
    """Build a full factorial grid for reference."""
    V = range(ranges["V_kmh"][0], ranges["V_kmh"][1] + 1, 1)
    h = range(ranges["h_mm"][0], ranges["h_mm"][1] + 1, 1)
    a = range(ranges["alpha_deg"][0], ranges["alpha_deg"][1] + 1, 1)
    grid = list(product(V, h, a))
    df = pd.DataFrame(grid, columns=["V_kmh", "h_mm", "alpha_deg"])
    df.insert(0, "ff_id", [f"ff_{i+1:05d}" for i in range(len(df))])
    df["V_ms"] = df["V_kmh"] / 3.6
    df["h_m"] = df["h_mm"] / 1000.0
    return df

def build_integer_lhs_samples(
    n: int,
    ranges: dict,
    seed: int,
    attempts: int = 1500,
    per_attempt_tries: int = 60
) -> tuple[pd.DataFrame, float]:
    """Build LHS samples rounded to nearest integer with duplication checks."""
    cols = list(ranges.keys())
    d = len(cols)
    best_df, best_score = None, -np.inf

    for k in range(attempts):
        U = maximin_lhs(n, d, seed=seed + 97 * k, n_tries=per_attempt_tries)
        df = map_unit_to_ranges(U, ranges)

        for c in cols:
            lo, hi = ranges[c]
            df[c] = np.rint(df[c]).astype(int).clip(lo, hi)

        # Skip if duplicates exist after rounding
        if df.duplicated(subset=cols).any():
            continue

        Un = normalize_to_unit(df[cols], ranges)
        score = min_pairwise_distance(Un)
        if score > best_score:
            best_score = score
            best_df = df.copy()

    if best_df is None:
        raise RuntimeError("Failed to obtain unique rounded samples. Try increasing attempts or changing the seed.")

    best_df.insert(0, "case_id", [f"case_{i+1:03d}" for i in range(len(best_df))])
    best_df["V_ms"] = best_df["V_kmh"] / 3.6
    best_df["h_m"] = best_df["h_mm"] / 1000.0
    return best_df, best_score

def plot_histograms(df_core: pd.DataFrame, outpath: Path):
    cols = df_core.columns.tolist()
    n = len(cols)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    plt.figure(figsize=(4 * ncols, 3 * nrows))
    for i, c in enumerate(cols, start=1):
        ax = plt.subplot(nrows, ncols, i)
        ax.hist(df_core[c].to_numpy(dtype=float), bins=10)
        ax.set_title(c)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()

def plot_pairwise_scatter(df_core: pd.DataFrame, outpath: Path):
    cols = df_core.columns.tolist()
    n = len(cols)
    plt.figure(figsize=(3.2 * n, 3.2 * n))
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            ax = plt.subplot(n, n, i * n + j + 1)
            if i == j:
                ax.hist(df_core[ci].to_numpy(dtype=float), bins=10)
            else:
                ax.scatter(df_core[cj].to_numpy(dtype=float), df_core[ci].to_numpy(dtype=float), s=14)
            if i == n - 1:
                ax.set_xlabel(cj)
            else:
                ax.set_xticks([])
            if j == 0:
                ax.set_ylabel(ci)
            else:
                ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()

def plot_nn_distance(df_core: pd.DataFrame, ranges: dict, outpath: Path):
    U = normalize_to_unit(df_core, ranges)
    D = np.linalg.norm(U[:, None, :] - U[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    nn = np.min(D, axis=1)

    plt.figure(figsize=(6, 4))
    plt.hist(nn, bins=10)
    plt.xlabel("Nearest-neighbor distance (normalized space)")
    plt.ylabel("Count")
    plt.title("Space-filling diagnostic (higher is better)")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Generate Maximin Latin Hypercube Samples.")
    parser.add_argument("--outdir", type=str, default="../data", help="Output directory for generated files.")
    parser.add_argument("--nsamples", type=int, default=N_SAMPLES, help="Number of samples to generate.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    ranges = sort_ranges(DEFAULT_RANGES)

    prefix = (
        f"doe_gokart_N{args.nsamples}"
        f"_V{ranges['V_kmh'][0]}-{ranges['V_kmh'][1]}"
        f"_h{ranges['h_mm'][0]}-{ranges['h_mm'][1]}"
        f"_a{ranges['alpha_deg'][0]}-{ranges['alpha_deg'][1]}"
    )

    ff_xlsx = outdir / f"DOE_full_factorial_{prefix}.xlsx"
    sample_xlsx = outdir / f"DOE_sample_LHS_{prefix}.xlsx"
    template_xlsx = outdir / f"DOE_input_output_template_{prefix}.xlsx"

    plot_hist = outdir / f"{prefix}_hist.png"
    plot_pairs = outdir / f"{prefix}_pairs.png"
    plot_nn = outdir / f"{prefix}_nn_dist.png"

    print("Generating full factorial grid...")
    df_ff = build_full_factorial(ranges)
    
    print(f"Generating LHS {args.nsamples} samples...")
    df_sample, score = build_integer_lhs_samples(args.nsamples, ranges, SEED)

    with pd.ExcelWriter(ff_xlsx, engine="openpyxl") as writer:
        df_ff.to_excel(writer, sheet_name="full_factorial", index=False)

    with pd.ExcelWriter(sample_xlsx, engine="openpyxl") as writer:
        df_sample.to_excel(writer, sheet_name=f"sample_N{args.nsamples}", index=False)

    df_template = df_sample.copy()
    for col in ["Cd", "Cl", "Drag_N", "Lift_N", "Residuals_ok(Y/N)", "Mesh_level", "Iterations", "Notes"]:
        df_template[col] = ""
    with pd.ExcelWriter(template_xlsx, engine="openpyxl") as writer:
        df_template.to_excel(writer, sheet_name="input_output_template", index=False)

    core = df_sample[["V_kmh", "h_mm", "alpha_deg"]]
    plot_histograms(core, plot_hist)
    plot_pairwise_scatter(core, plot_pairs)
    plot_nn_distance(core, ranges, plot_nn)

    print("[OK] Output files generated successfully:")
    print(f" - {ff_xlsx}")
    print(f" - {sample_xlsx}")
    print(f" - {template_xlsx}")
    print(f" - {plot_hist}")
    print(f" - {plot_pairs}")
    print(f" - {plot_nn}")
    print(f"[INFO] Full factorial rows = {len(df_ff)}")
    print(f"[INFO] Best min NN distance (normalized) after rounding = {score:.4f}")

if __name__ == "__main__":
    main()
