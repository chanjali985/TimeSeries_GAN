# === plot_cdf_comparison.py (simplified) ===
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance, ks_2samp

# --- Config ---
DATA_DIR = 'data'
RAW_PATH = os.path.join(DATA_DIR, 'raw_data.csv')
SYN_FILES = {
    'low': os.path.join(DATA_DIR, 'synthetic_data_low.csv'),
    'sustainable': os.path.join(DATA_DIR, 'synthetic_data_sustainable.csv'),
    'peak': os.path.join(DATA_DIR, 'synthetic_data_peak.csv')
}
LOAD_RANGES = {
    'low': (0, 30),
    'sustainable': (30, 80),
    'peak': (80, 100)
}
FEATURES = ['power', 'memory']
LOAD_COL = 'cpu_util_percent'

# --- Helper: Plot CDF ---
def plot_cdf(real, syn, feature, load_type, out_dir):
    real = real.dropna()
    syn = syn.dropna()
    if len(real) == 0 or len(syn) == 0:
        print(f"[WARN] Skipping {feature} ({load_type}): real or synthetic data is empty.")
        return
    real_sorted = np.sort(real)
    syn_sorted = np.sort(syn)
    real_cdf = np.arange(1, len(real_sorted)+1) / len(real_sorted)
    syn_cdf = np.arange(1, len(syn_sorted)+1) / len(syn_sorted)
    plt.figure(figsize=(8,6))
    plt.plot(real_sorted, real_cdf, label='Real', color='blue')
    plt.plot(syn_sorted, syn_cdf, label='Synthetic', color='orange')
    plt.xlabel(feature.capitalize())
    plt.ylabel('CDF')
    plt.title(f'CDF Comparison: {feature.capitalize()} ({load_type.capitalize()} Load)')
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f'cdf_{feature}_{load_type}.png')
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")
    # Print statistics
    w_dist = wasserstein_distance(real, syn)
    ks_stat, ks_p = ks_2samp(real, syn)
    print(f"{feature.capitalize()} ({load_type}): Wasserstein={w_dist:.4f}, KS={ks_stat:.4f}, p={ks_p:.4f}")

# --- Main ---
def main():
    if not os.path.exists(RAW_PATH):
        print(f"Raw data not found: {RAW_PATH}")
        return
    df_real = pd.read_csv(RAW_PATH)
    for load_type, (min_load, max_load) in LOAD_RANGES.items():
        syn_path = SYN_FILES[load_type]
        if not os.path.exists(syn_path):
            print(f"Synthetic data not found: {syn_path}")
            continue
        df_syn = pd.read_csv(syn_path)
        df_real_load = df_real[(df_real[LOAD_COL] >= min_load) & (df_real[LOAD_COL] < max_load)]
        for feature in FEATURES:
            plot_cdf(df_real_load[feature], df_syn[feature], feature, load_type, DATA_DIR)

if __name__ == '__main__':
    main()