# === visualize_results.py ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# import seaborn as sns  # Optional for styling
from scipy.stats import wasserstein_distance, ks_2samp
import os

def create_comprehensive_visualizations():
    print("=== Creating Comprehensive TimeGAN Visualizations ===\n")
    
    # Load data
    raw_data = pd.read_csv('data/raw_data.csv')
    syn_files = {
        'Low Load': 'data/synthetic_data_low.csv',
        'Sustainable Load': 'data/synthetic_data_sustainable.csv',
        'Peak Load': 'data/synthetic_data_peak.csv'
    }
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 24))
    
    # 1. Distribution Comparison (3x3 grid)
    features = ['cpu_util_percent', 'memory', 'power']
    load_types = ['Low Load', 'Sustainable Load', 'Peak Load']
    
    for i, feature in enumerate(features):
        for j, load_type in enumerate(load_types):
            ax = plt.subplot(4, 3, i*3 + j + 1)
            
            # Plot real data
            ax.hist(raw_data[feature], bins=50, alpha=0.6, label='Real', density=True, color='blue')
            
            # Plot synthetic data
            if os.path.exists(syn_files[load_type]):
                syn_data = pd.read_csv(syn_files[load_type])
                ax.hist(syn_data[feature], bins=50, alpha=0.6, label='Synthetic', density=True, color='orange')
            
            ax.set_title(f'{feature.replace("_", " ").title()} - {load_type}')
            ax.set_xlabel(feature.replace('_', ' ').title())
            ax.set_ylabel('Density')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    # 2. Time Series Comparison
    for i, load_type in enumerate(load_types):
        ax = plt.subplot(4, 3, 10 + i)
        
        if os.path.exists(syn_files[load_type]):
            syn_data = pd.read_csv(syn_files[load_type])
            # Plot first sequence
            sequence_0 = syn_data[syn_data['sequence_id'] == 0]
            ax.plot(sequence_0['time_step'], sequence_0['cpu_util_percent'], 
                   label='CPU', color='red', linewidth=2)
            ax.plot(sequence_0['time_step'], sequence_0['memory'], 
                   label='Memory', color='blue', linewidth=2)
            ax.plot(sequence_0['time_step'], sequence_0['power'], 
                   label='Power', color='green', linewidth=2)
            
            ax.set_title(f'Time Series - {load_type}')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/comprehensive_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: data/comprehensive_visualization.png")
    
    # 3. Statistical Summary Table
    print("\n=== Statistical Summary ===")
    print(f"{'Load Type':<15} {'Feature':<15} {'Real Mean':<10} {'Syn Mean':<10} {'Real Std':<10} {'Syn Std':<10} {'Wasserstein':<12}")
    print("-" * 100)
    
    for load_type, file_path in syn_files.items():
        if os.path.exists(file_path):
            syn_data = pd.read_csv(file_path)
            for feature in features:
                real_mean = raw_data[feature].mean()
                syn_mean = syn_data[feature].mean()
                real_std = raw_data[feature].std()
                syn_std = syn_data[feature].std()
                w_dist = wasserstein_distance(raw_data[feature], syn_data[feature])
                
                print(f"{load_type:<15} {feature:<15} {real_mean:<10.2f} {syn_mean:<10.2f} {real_std:<10.2f} {syn_std:<10.2f} {w_dist:<12.2f}")
    
    # 4. Feature Correlation Analysis
    print("\n=== Feature Correlation Analysis ===")
    print("Real Data Correlations:")
    print(raw_data[features].corr())
    
    print("\nSynthetic Data Correlations (Low Load):")
    if os.path.exists(syn_files['Low Load']):
        syn_data = pd.read_csv(syn_files['Low Load'])
        print(syn_data[features].corr())
    
    # 5. Create correlation comparison plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, (load_type, file_path) in enumerate(syn_files.items()):
        if os.path.exists(file_path):
            syn_data = pd.read_csv(file_path)
            
            # Real data correlation
            real_corr = raw_data[features].corr()
            im1 = axes[i].imshow(real_corr, cmap='coolwarm', vmin=-1, vmax=1)
            axes[i].set_title(f'{load_type} - Real vs Synthetic')
            axes[i].set_xticks(range(len(features)))
            axes[i].set_yticks(range(len(features)))
            axes[i].set_xticklabels(features, rotation=45)
            axes[i].set_yticklabels(features)
            
            # Add correlation values
            for j in range(len(features)):
                for k in range(len(features)):
                    text = axes[i].text(k, j, f'{real_corr.iloc[j, k]:.2f}',
                                       ha="center", va="center", color="black", fontsize=10)
    
    plt.colorbar(im1, ax=axes.ravel().tolist())
    plt.tight_layout()
    plt.savefig('data/correlation_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: data/correlation_analysis.png")
    
    # 6. Export summary statistics
    summary_data = []
    for load_type, file_path in syn_files.items():
        if os.path.exists(file_path):
            syn_data = pd.read_csv(file_path)
            for feature in features:
                summary_data.append({
                    'Load_Type': load_type,
                    'Feature': feature,
                    'Real_Mean': raw_data[feature].mean(),
                    'Syn_Mean': syn_data[feature].mean(),
                    'Real_Std': raw_data[feature].std(),
                    'Syn_Std': syn_data[feature].std(),
                    'Real_Min': raw_data[feature].min(),
                    'Syn_Min': syn_data[feature].min(),
                    'Real_Max': raw_data[feature].max(),
                    'Syn_Max': syn_data[feature].max(),
                    'Wasserstein_Distance': wasserstein_distance(raw_data[feature], syn_data[feature])
                })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('data/synthetic_data_summary.csv', index=False)
    print("✓ Saved: data/synthetic_data_summary.csv")
    
    print("\n=== Visualization Complete ===")
    print("Generated files:")
    print("- data/comprehensive_visualization.png")
    print("- data/correlation_analysis.png") 
    print("- data/synthetic_data_summary.csv")

if __name__ == '__main__':
    create_comprehensive_visualizations() 