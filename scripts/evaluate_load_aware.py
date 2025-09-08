# === evaluate_load_aware.py (Load-Aware Evaluation) ===
import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wasserstein_distance, ks_2samp, pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# --- Load Configuration ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
REAL_PATH = os.path.join('data', 'raw_data.csv')
LOAD_SEQUENCES_PATH = os.path.join('data', 'load_sequences.npz')

with open(CONFIG_PATH) as f:
    config = json.load(f)

FEATURES = config['features']
LOAD_CONDITIONS = config['load_conditions']
LOAD_BINS = config['load_bins']

# --- Load Real Data ---
print("[INFO] Loading real data...")
real_df = pd.read_csv(REAL_PATH)
real_df['timestamp'] = pd.to_datetime(real_df['timestamp'])

# --- Load Real Sequences by Load Condition ---
if os.path.exists(LOAD_SEQUENCES_PATH):
    load_sequences = np.load(LOAD_SEQUENCES_PATH)
    print("[INFO] Loaded pre-computed load sequences")
else:
    print("[WARN] Load sequences not found. Computing load-aware real data...")
    load_sequences = None

def categorize_real_data_by_load(df, load_conditions, sequence_length=24):
    """Categorize real data into load conditions"""
    real_by_load = {load: [] for load in load_conditions}
    
    # Group by machine_id if available
    if 'machine_id' in df.columns:
        groups = df.groupby('machine_id')
    else:
        groups = [('global', df)]
    
    for machine_id, group in groups:
        group = group.sort_values('timestamp')
        if len(group) < sequence_length:
            continue
            
        data_values = group[FEATURES].values
        
        for i in range(len(data_values) - sequence_length + 1):
            seq = data_values[i:i + sequence_length]
            
            # Calculate average CPU load for this sequence
            avg_cpu_load = np.mean(seq[:, 0])  # CPU is first feature
            
            # Determine which load condition this sequence belongs to
            target_load = None
            min_distance = float('inf')
            
            for load in load_conditions:
                distance = abs(avg_cpu_load - load)
                if distance < min_distance:
                    min_distance = distance
                    target_load = load
            
            if target_load is not None:
                real_by_load[target_load].append(seq)
    
    return real_by_load

def calculate_metrics(real_data, synthetic_data, feature_names):
    """Calculate comprehensive evaluation metrics"""
    metrics = {}
    
    for i, feature in enumerate(feature_names):
        real_feature = real_data[:, :, i].flatten()
        syn_feature = synthetic_data[:, :, i].flatten()
        
        # Statistical metrics
        metrics[f'{feature}_wasserstein'] = wasserstein_distance(real_feature, syn_feature)
        ks_stat, ks_p = ks_2samp(real_feature, syn_feature)
        metrics[f'{feature}_ks_stat'] = ks_stat
        metrics[f'{feature}_ks_p'] = ks_p
        
        # Correlation metrics
        if len(real_feature) == len(syn_feature):
            corr, corr_p = pearsonr(real_feature, syn_feature)
            metrics[f'{feature}_correlation'] = corr
            metrics[f'{feature}_correlation_p'] = corr_p
        
        # Error metrics
        metrics[f'{feature}_mse'] = mean_squared_error(real_feature, syn_feature)
        metrics[f'{feature}_mae'] = mean_absolute_error(real_feature, syn_feature)
        
        # Distribution metrics
        metrics[f'{feature}_real_mean'] = np.mean(real_feature)
        metrics[f'{feature}_syn_mean'] = np.mean(syn_feature)
        metrics[f'{feature}_real_std'] = np.std(real_feature)
        metrics[f'{feature}_syn_std'] = np.std(syn_feature)
    
    return metrics

def create_comparison_plots(real_data, synthetic_data, load_level, feature_names, save_dir="data"):
    """Create comprehensive comparison plots"""
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'Load {load_level}% - Real vs Synthetic Comparison', fontsize=16)
    
    for i, feature in enumerate(feature_names):
        row = i // 3
        col = i % 3
        
        real_feature = real_data[:, :, i].flatten()
        syn_feature = synthetic_data[:, :, i].flatten()
        
        # Histogram comparison
        axes[row, col].hist(real_feature, bins=50, alpha=0.7, label='Real', density=True)
        axes[row, col].hist(syn_feature, bins=50, alpha=0.7, label='Synthetic', density=True)
        axes[row, col].set_xlabel(feature)
        axes[row, col].set_ylabel('Density')
        axes[row, col].set_title(f'{feature} Distribution')
        axes[row, col].legend()
        axes[row, col].grid(True, alpha=0.3)
    
    # Time series comparison (sample)
    sample_real = real_data[0]  # First sequence
    sample_syn = synthetic_data[0]
    time_steps = np.arange(sample_real.shape[0])
    
    axes[1, 2].plot(time_steps, sample_real[:, 0], label='Real CPU', linewidth=2)
    axes[1, 2].plot(time_steps, sample_syn[:, 0], label='Synthetic CPU', linewidth=2, linestyle='--')
    axes[1, 2].set_xlabel('Time Steps')
    axes[1, 2].set_ylabel('CPU Utilization (%)')
    axes[1, 2].set_title('Sample Time Series Comparison')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/load_{load_level}_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Comparison plot saved for load {load_level}%")

# --- Main Evaluation ---
print("[INFO] Starting load-aware evaluation...")

# Load or compute real data by load
if load_sequences is not None:
    real_by_load = {}
    for load in LOAD_CONDITIONS:
        key = f'sequences_{load}'
        if key in load_sequences:
            real_by_load[load] = load_sequences[key]
        else:
            real_by_load[load] = []
else:
    real_by_load = categorize_real_data_by_load(real_df, LOAD_CONDITIONS)

# Evaluate each load condition
all_metrics = {}
load_summary = {}

for load in LOAD_CONDITIONS:
    print(f"\n[INFO] Evaluating load {load}%")
    
    # Load synthetic data
    syn_path = os.path.join('data', f'synthetic_timegan_{load}.csv')
    if not os.path.exists(syn_path):
        print(f"[WARN] Synthetic data not found for load {load}%")
        continue
    
    syn_df = pd.read_csv(syn_path)
    
    # Prepare synthetic data
    synthetic_data = syn_df[FEATURES].values.reshape(-1, 24, len(FEATURES))
    
    # Get real data for this load
    real_data = real_by_load.get(load, [])
    if len(real_data) == 0:
        print(f"[WARN] No real data found for load {load}%")
        continue
    
    real_data = np.array(real_data)
    
    print(f"[INFO] Real sequences: {len(real_data)}")
    print(f"[INFO] Synthetic sequences: {len(synthetic_data)}")
    
    # Calculate metrics
    metrics = calculate_metrics(real_data, synthetic_data, FEATURES)
    all_metrics[load] = metrics
    
    # Create comparison plots
    create_comparison_plots(real_data, synthetic_data, load, FEATURES)
    
    # Load-specific summary
    load_summary[load] = {
        'real_sequences': len(real_data),
        'synthetic_sequences': len(synthetic_data),
        'cpu_alignment_error': abs(metrics['cpu_util_percent_real_mean'] - load),
        'wasserstein_avg': np.mean([metrics[f'{f}_wasserstein'] for f in FEATURES]),
        'ks_p_avg': np.mean([metrics[f'{f}_ks_p'] for f in FEATURES])
    }

# --- Print Results ---
print("\n" + "="*80)
print("LOAD-AWARE EVALUATION RESULTS")
print("="*80)

for load, summary in load_summary.items():
    print(f"\nLoad {load}%:")
    print(f"  Real sequences: {summary['real_sequences']}")
    print(f"  Synthetic sequences: {summary['synthetic_sequences']}")
    print(f"  CPU alignment error: {summary['cpu_alignment_error']:.2f}%")
    print(f"  Average Wasserstein distance: {summary['wasserstein_avg']:.4f}")
    print(f"  Average KS p-value: {summary['ks_p_avg']:.4f}")

# --- Create Summary Visualization ---
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# CPU alignment errors
loads = list(load_summary.keys())
cpu_errors = [load_summary[load]['cpu_alignment_error'] for load in loads]
axes[0, 0].bar(loads, cpu_errors, color='skyblue')
axes[0, 0].set_xlabel('Load Level (%)')
axes[0, 0].set_ylabel('CPU Alignment Error (%)')
axes[0, 0].set_title('CPU Load Alignment Accuracy')
axes[0, 0].grid(True, alpha=0.3)

# Wasserstein distances
wasserstein_avgs = [load_summary[load]['wasserstein_avg'] for load in loads]
axes[0, 1].bar(loads, wasserstein_avgs, color='lightcoral')
axes[0, 1].set_xlabel('Load Level (%)')
axes[0, 1].set_ylabel('Average Wasserstein Distance')
axes[0, 1].set_title('Distribution Similarity')
axes[0, 1].grid(True, alpha=0.3)

# KS p-values
ks_p_avgs = [load_summary[load]['ks_p_avg'] for load in loads]
axes[1, 0].bar(loads, ks_p_avgs, color='lightgreen')
axes[1, 0].set_xlabel('Load Level (%)')
axes[1, 0].set_ylabel('Average KS p-value')
axes[1, 0].set_title('Statistical Similarity')
axes[1, 0].grid(True, alpha=0.3)

# Sequence counts
real_counts = [load_summary[load]['real_sequences'] for load in loads]
syn_counts = [load_summary[load]['synthetic_sequences'] for load in loads]
x = np.arange(len(loads))
width = 0.35
axes[1, 1].bar(x - width/2, real_counts, width, label='Real', color='blue', alpha=0.7)
axes[1, 1].bar(x + width/2, syn_counts, width, label='Synthetic', color='orange', alpha=0.7)
axes[1, 1].set_xlabel('Load Level (%)')
axes[1, 1].set_ylabel('Number of Sequences')
axes[1, 1].set_title('Data Volume Comparison')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(loads)
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("data/load_aware_evaluation_summary.png", dpi=300, bbox_inches='tight')
plt.close()

# --- Save Detailed Metrics ---
metrics_df = pd.DataFrame(all_metrics).T
metrics_df.to_csv("data/load_aware_metrics.csv")
print(f"\n[INFO] Detailed metrics saved to data/load_aware_metrics.csv")
print(f"[INFO] Summary visualization saved to data/load_aware_evaluation_summary.png")

print("\n[INFO] Load-aware evaluation completed!") 