import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wasserstein_distance, ks_2samp

CONFIG_PATH = os.path.join('config', 'timegan_config.json')
REAL_PATH = os.path.join('data', 'raw_data.csv')
SYN_PATH = os.path.join('data', 'synthetic_timegan.csv')

with open(CONFIG_PATH) as f:
    config = json.load(f)
FEATURES = config['features']

# Load real and synthetic data
real_df = pd.read_csv(REAL_PATH)
syn_df = pd.read_csv(SYN_PATH)

# For fair comparison, flatten synthetic data to match real data shape
syn_flat = syn_df[FEATURES].values.flatten()
real_flat = real_df[FEATURES].values.flatten()

# KDE plots for each feature
for col in FEATURES:
    plt.figure(figsize=(10, 4))
    sns.kdeplot(real_df[col], label='Real', fill=True)
    sns.kdeplot(syn_df[col], label='Synthetic', fill=True)
    plt.title(f'Distribution: {col}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'data/timegan_distribution_{col}.png')
    plt.close()
    print(f'[INFO] Saved: data/timegan_distribution_{col}.png')

# Quantitative metrics
print('\n[INFO] Quantitative Evaluation:')
for col in FEATURES:
    real = real_df[col]
    syn = syn_df[col]
    w_dist = wasserstein_distance(real, syn)
    ks_stat, ks_p = ks_2samp(real, syn)
    print(f'Feature: {col}')
    print(f'  Wasserstein Distance: {w_dist:.4f}')
    print(f'  KS Statistic: {ks_stat:.4f}, p-value: {ks_p:.4f}') 