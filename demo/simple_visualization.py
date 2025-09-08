# === simple_visualization.py ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
import os

def create_simple_visualization():
    print("=== Creating Essential TimeGAN Visualization ===\n")
    
    # Load data
    raw_data = pd.read_csv('data/raw_data.csv')
    syn_files = {
        'Low Load': 'data/synthetic_data_low.csv',
        'Sustainable Load': 'data/synthetic_data_sustainable.csv',
        'Peak Load': 'data/synthetic_data_peak.csv'
    }
    
    # Create one comprehensive figure
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    features = ['cpu_util_percent', 'memory', 'power']
    load_types = ['Low Load', 'Sustainable Load', 'Peak Load']
    
    for i, feature in enumerate(features):
        for j, load_type in enumerate(load_types):
            ax = axes[i, j]
            
            # Plot real data
            ax.hist(raw_data[feature], bins=30, alpha=0.6, label='Real', density=True, color='blue')
            
            # Plot synthetic data
            if os.path.exists(syn_files[load_type]):
                syn_data = pd.read_csv(syn_files[load_type])
                ax.hist(syn_data[feature], bins=30, alpha=0.6, label='Synthetic', density=True, color='orange')
            
            ax.set_title(f'{feature.replace("_", " ").title()} - {load_type}')
            ax.set_xlabel(feature.replace('_', ' ').title())
            ax.set_ylabel('Density')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/timegan_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: data/timegan_comparison.png")
    
    # Create summary statistics
    print("\n=== Summary Statistics ===")
    summary_data = []
    
    for load_type, file_path in syn_files.items():
        if os.path.exists(file_path):
            syn_data = pd.read_csv(file_path)
            for feature in features:
                real_mean = raw_data[feature].mean()
                syn_mean = syn_data[feature].mean()
                real_std = raw_data[feature].std()
                syn_std = syn_data[feature].std()
                w_dist = wasserstein_distance(raw_data[feature], syn_data[feature])
                
                summary_data.append({
                    'Load_Type': load_type,
                    'Feature': feature,
                    'Real_Mean': real_mean,
                    'Syn_Mean': syn_mean,
                    'Real_Std': real_std,
                    'Syn_Std': syn_std,
                    'Wasserstein_Distance': w_dist
                })
                
                print(f"{load_type} - {feature}: Real({real_mean:.2f}±{real_std:.2f}) vs Syn({syn_mean:.2f}±{syn_std:.2f}) | W={w_dist:.2f}")
    
    # Save summary
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('data/timegan_summary.csv', index=False)
    print("\n✓ Saved: data/timegan_summary.csv")
    
    print("\n=== Essential Visualization Complete ===")
    print("Generated files:")
    print("- data/timegan_comparison.png (comprehensive comparison)")
    print("- data/timegan_summary.csv (statistics summary)")

if __name__ == '__main__':
    create_simple_visualization() 