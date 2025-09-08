import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wasserstein_distance, ks_2samp

CONFIG_PATH = os.path.join('config', 'timegan_config.json')
REAL_PATH = os.path.join('data', 'raw_data.csv')

with open(CONFIG_PATH) as f:
    config = json.load(f)
FEATURES = config['features']
LOADS = [30, 60, 90]  # Match with generation loads

# Load real data
real_df = pd.read_csv(REAL_PATH)

# Evaluate each synthetic set
for load in LOADS:
    print(f"\n[INFO] Evaluating synthetic data for load {load}%")
    syn_path = os.path.join('data', f'synthetic_timegan_{load}.csv')
    if not os.path.exists(syn_path):
        print(f"[WARN] File not found: {syn_path}")
        continue

    syn_df = pd.read_csv(syn_path)

    # KDE plots
    for col in FEATURES:
        plt.figure(figsize=(10, 4))
        sns.kdeplot(real_df[col], label='Real', fill=True)
        sns.kdeplot(syn_df[col], label='Synthetic', fill=True)
        plt.title(f'KDE - {col} @ Load {load}%')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'data/timegan_kde_{col}_{load}.png')
        plt.close()
        print(f'[INFO] Saved: data/timegan_kde_{col}_{load}.png')

    # Quantitative metrics
    print(f'\nQuantitative Metrics @ Load {load}%')
    for col in FEATURES:
        real = real_df[col]
        syn = syn_df[col]
        w_dist = wasserstein_distance(real, syn)
        ks_stat, ks_p = ks_2samp(real, syn)
        print(f'Feature: {col}')
        print(f'  Wasserstein Distance: {w_dist:.4f}')
        print(f'  KS Statistic: {ks_stat:.4f}, p-value: {ks_p:.4f}') 