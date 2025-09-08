import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wasserstein_distance, ks_2samp
from statsmodels.tsa.stattools import acf
import os

def analyze_data_quality():
    print("=== TimeGAN Data Quality Analysis ===\n")
    
    # Load data
    raw_data = pd.read_csv('data/raw_data.csv')
    processed_data = pd.read_csv('data/processed_data.csv')
    synthetic_files = {
        '30': 'data/synthetic_timegan_30.0.csv',
        '60': 'data/synthetic_timegan_60.0.csv',
        '90': 'data/synthetic_timegan_90.0.csv'
    }
    
    # Raw Data Analysis
    print("1. RAW DATA ANALYSIS:")
    print(f"   Shape: {raw_data.shape}")
    print(f"   Columns: {list(raw_data.columns)}")
    print(f"   Date range: {raw_data['timestamp'].min()} to {raw_data['timestamp'].max()}")
    for col in ['cpu_util_percent', 'memory', 'power']:
        print(f"   {col}:")
        print(f"     Range: [{raw_data[col].min():.2f}, {raw_data[col].max():.2f}]")
        print(f"     Mean: {raw_data[col].mean():.2f}")
        print(f"     Std: {raw_data[col].std():.2f}")
    
    # Processed Data Analysis
    print("\n2. PROCESSED DATA ANALYSIS:")
    print(f"   Shape: {processed_data.shape}")
    print(f"   Columns: {list(processed_data.columns)}")
    for col in processed_data.columns:
        if col == 'timestamp':
            continue
        print(f"   {col}:")
        print(f"     Range: [{processed_data[col].min():.4f}, {processed_data[col].max():.4f}]")
        print(f"     Mean: {processed_data[col].mean():.4f}")
        print(f"     Std: {processed_data[col].std():.4f}")
    
    # Synthetic Data Analysis
    print("\n3. SYNTHETIC DATA ANALYSIS:")
    available_synthetic = {}
    for load, file_path in synthetic_files.items():
        if os.path.exists(file_path):
            available_synthetic[load] = pd.read_csv(file_path)
            print(f"\n   LOAD {load}%:")
            print(f"     Shape: {available_synthetic[load].shape}")
            print(f"     Columns: {list(available_synthetic[load].columns)}")
            for col in ['cpu_util_percent', 'memory', 'power']:
                print(f"     {col}:")
                print(f"       Range: [{available_synthetic[load][col].min():.2f}, {available_synthetic[load][col].max():.2f}]")
                print(f"       Mean: {available_synthetic[load][col].mean():.2f}")
                print(f"       Std: {available_synthetic[load][col].std():.2f}")
        else:
            print(f"\n   LOAD {load}%: File not found ({file_path})")
    
    if not available_synthetic:
        print("   No synthetic data found. Run generation script first.")
        return
    
    # Statistical Comparison
    print("\n4. STATISTICAL COMPARISON:")
    for load, syn_data in available_synthetic.items():
        print(f"\n   LOAD {load}%:")
        for feature in ['cpu_util_percent', 'memory', 'power']:
            real = raw_data[feature]
            syn = syn_data[feature]
            wd = wasserstein_distance(real, syn)
            ks_stat, ks_p = ks_2samp(real, syn)
            print(f"     {feature}:")
            print(f"       Wasserstein Distance: {wd:.4f}")
            print(f"       KS Statistic: {ks_stat:.4f} (p={ks_p:.4f})")
    
    # Autocorrelation Comparison
    print("\n5. AUTOCORRELATION COMPARISON:")
    for load, syn_data in available_synthetic.items():
        print(f"\n   LOAD {load}%:")
        for feature in ['cpu_util_percent', 'memory', 'power']:
            real_acf = acf(raw_data[feature].head(1000), nlags=20, fft=True)
            syn_acf = acf(syn_data[feature].head(1000), nlags=20, fft=True)
            corr = np.corrcoef(real_acf, syn_acf)[0, 1]
            print(f"     {feature}: ACF Correlation = {corr:.4f}")
            
            plt.figure(figsize=(8, 4))
            plt.plot(real_acf, label='Real', marker='o')
            plt.plot(syn_acf, label='Synthetic', marker='x')
            plt.title(f'ACF Comparison - {feature} (Load {load}%)')
            plt.xlabel('Lag')
            plt.ylabel('Autocorrelation')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(f'data/acf_{feature}_{load}.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"     Saved: data/acf_{feature}_{load}.png")
    
    # Distribution Plots
    print("\n6. DISTRIBUTION PLOTS:")
    fig, axes = plt.subplots(3, len(available_synthetic), figsize=(5 * len(available_synthetic), 12))
    if len(available_synthetic) == 1:
        axes = axes.reshape(-1, 1)
    for i, feature in enumerate(['cpu_util_percent', 'memory', 'power']):
        for j, (load, syn_data) in enumerate(available_synthetic.items()):
            axes[i, j].hist(raw_data[feature], bins=30, alpha=0.5, label='Real', density=True)
            axes[i, j].hist(syn_data[feature], bins=30, alpha=0.5, label='Synthetic', density=True)
            axes[i, j].set_title(f'{feature} - Load {load}%')
            axes[i, j].legend()
            axes[i, j].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('data/comparison_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   Saved: data/comparison_distributions.png")