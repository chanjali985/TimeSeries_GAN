# === diagnose_data_accuracy.py (Data Accuracy Diagnosis) ===
import numpy as np
import pandas as pd
import os
import json
import matplotlib.pyplot as plt
from joblib import load
import warnings
warnings.filterwarnings('ignore')

# --- Load Configuration ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

features = config['features']
seq_len = config['sequence_length']
load_conditions = config['load_conditions']
conditioning_weight = config['conditioning']['weight']

print("=" * 60)
print("DATA ACCURACY DIAGNOSIS")
print("=" * 60)

# --- Issue 1: Check Load Conditioning Weight ---
print(f"\n1. LOAD CONDITIONING WEIGHT ANALYSIS")
print(f"   Current conditioning weight: {conditioning_weight}")
if conditioning_weight < 5.0:
    print(f"   ⚠️  WARNING: Conditioning weight may be too low")
    print(f"   RECOMMENDATION: Increase to 15.0-20.0 for better load alignment")
else:
    print(f"   ✓ Conditioning weight appears adequate")

# --- Issue 2: Check Training Data Distribution ---
print(f"\n2. TRAINING DATA DISTRIBUTION ANALYSIS")
try:
    sequences = np.load('data/timegan_sequences.npy')
    print(f"   Total sequences: {len(sequences)}")
    
    # Analyze load distribution in training data
    cpu_means = []
    for seq in sequences:
        avg_cpu = np.mean(seq[:, 0]) * 100  # Convert to percentage
        cpu_means.append(avg_cpu)
    
    cpu_means = np.array(cpu_means)
    print(f"   CPU load distribution in training data:")
    print(f"     Mean: {np.mean(cpu_means):.2f}%")
    print(f"     Std: {np.std(cpu_means):.2f}%")
    print(f"     Min: {np.min(cpu_means):.2f}%")
    print(f"     Max: {np.max(cpu_means):.2f}%")
    
    # Check if training data has good coverage of target loads
    for load in load_conditions:
        load_range = (load - 10, load + 10)
        in_range = np.sum((cpu_means >= load_range[0]) & (cpu_means <= load_range[1]))
        percentage = (in_range / len(cpu_means)) * 100
        print(f"     Load {load}% (±10%): {in_range} sequences ({percentage:.1f}%)")
        
        if percentage < 10:
            print(f"     ⚠️  WARNING: Insufficient training data for load {load}%")
    
except Exception as e:
    print(f"   ❌ ERROR: Could not analyze training data: {e}")

# --- Issue 3: Check Synthetic Data Quality ---
print(f"\n3. SYNTHETIC DATA QUALITY ANALYSIS")
for load in load_conditions:
    syn_path = f"data/synthetic_timegan_{load}.csv"
    if os.path.exists(syn_path):
        df = pd.read_csv(syn_path)
        cpu_mean = df['cpu_util_percent'].mean()
        cpu_std = df['cpu_util_percent'].std()
        cpu_min = df['cpu_util_percent'].min()
        cpu_max = df['cpu_util_percent'].max()
        
        print(f"\n   Load {load}%:")
        print(f"     Generated CPU: {cpu_mean:.2f}% ± {cpu_std:.2f}%")
        print(f"     CPU Range: [{cpu_min:.2f}, {cpu_max:.2f}]")
        print(f"     Target: {load}%")
        
        error = abs(cpu_mean - load)
        if error > 10:
            print(f"     ❌ HIGH ERROR: {error:.2f}% deviation from target")
        elif error > 5:
            print(f"     ⚠️  MODERATE ERROR: {error:.2f}% deviation from target")
        else:
            print(f"     ✓ GOOD: {error:.2f}% deviation from target")
        
        # Check for mode collapse (too many zeros)
        zero_percentage = (df['cpu_util_percent'] == 0).mean() * 100
        if zero_percentage > 50:
            print(f"     ❌ MODE COLLAPSE: {zero_percentage:.1f}% of values are zero")
        elif zero_percentage > 20:
            print(f"     ⚠️  POTENTIAL MODE COLLAPSE: {zero_percentage:.1f}% of values are zero")
        else:
            print(f"     ✓ Good diversity: {zero_percentage:.1f}% zeros")

# --- Issue 4: Check Scaler and Data Preprocessing ---
print(f"\n4. DATA PREPROCESSING ANALYSIS")
try:
    scaler = load('data/timegan_scaler.save')
    print(f"   Scaler loaded successfully")
    
    # Check if raw data exists
    if os.path.exists('data/raw_data.csv'):
        raw_df = pd.read_csv('data/raw_data.csv')
        print(f"   Raw data shape: {raw_df.shape}")
        print(f"   Raw CPU range: [{raw_df['cpu_util_percent'].min():.2f}, {raw_df['cpu_util_percent'].max():.2f}]")
        
        # Check for data quality issues
        invalid_cpu = ((raw_df['cpu_util_percent'] < 0) | (raw_df['cpu_util_percent'] > 100)).sum()
        if invalid_cpu > 0:
            print(f"   ⚠️  WARNING: {invalid_cpu} invalid CPU values in raw data")
        
        # Check for missing values
        missing_cpu = raw_df['cpu_util_percent'].isna().sum()
        if missing_cpu > 0:
            print(f"   ⚠️  WARNING: {missing_cpu} missing CPU values in raw data")
    
    if os.path.exists('data/processed_data.csv'):
        proc_df = pd.read_csv('data/processed_data.csv')
        print(f"   Processed data shape: {proc_df.shape}")
        print(f"   Processed CPU range: [{proc_df['cpu_util_percent'].min():.4f}, {proc_df['cpu_util_percent'].max():.4f}]")
        
except Exception as e:
    print(f"   ❌ ERROR: Could not analyze preprocessing: {e}")

# --- Issue 5: Model Architecture Analysis ---
print(f"\n5. MODEL ARCHITECTURE ANALYSIS")
print(f"   Sequence length: {seq_len}")
print(f"   Features: {features}")
print(f"   Load conditions: {load_conditions}")
print(f"   Hidden dimension: {config['hidden_dim']}")
print(f"   Noise dimension: {config['noise_dim']}")

# Check if models exist and are valid
model_files = [
    'models/timegan_generator_best.h5',
    'models/timegan_supervisor.h5',
    'models/timegan_recovery.h5',
    'models/timegan_embedder.h5',
    'models/timegan_discriminator.h5'
]

for model_file in model_files:
    if os.path.exists(model_file):
        size = os.path.getsize(model_file) / 1024  # KB
        print(f"   ✓ {os.path.basename(model_file)}: {size:.1f} KB")
    else:
        print(f"   ❌ {os.path.basename(model_file)}: MISSING")

# --- Issue 6: Recommendations ---
print(f"\n6. RECOMMENDATIONS")
print(f"   Based on the analysis, here are the recommended fixes:")

recommendations = []

# Check conditioning weight
if conditioning_weight < 10.0:
    recommendations.append("Increase conditioning weight to 15.0-20.0")

# Check for mode collapse
for load in load_conditions:
    syn_path = f"data/synthetic_timegan_{load}.csv"
    if os.path.exists(syn_path):
        df = pd.read_csv(syn_path)
        zero_percentage = (df['cpu_util_percent'] == 0).mean() * 100
        if zero_percentage > 30:
            recommendations.append(f"Retrain model with higher diversity loss for load {load}%")

# Check training data distribution
try:
    sequences = np.load('data/timegan_sequences.npy')
    cpu_means = [np.mean(seq[:, 0]) * 100 for seq in sequences]
    cpu_means = np.array(cpu_means)
    
    for load in load_conditions:
        load_range = (load - 10, load + 10)
        in_range = np.sum((cpu_means >= load_range[0]) & (cpu_means <= load_range[1]))
        percentage = (in_range / len(cpu_means)) * 100
        if percentage < 15:
            recommendations.append(f"Improve training data distribution for load {load}%")
except:
    recommendations.append("Check training data preprocessing")

# Add general recommendations
recommendations.extend([
    "Consider increasing training epochs",
    "Add gradient clipping to prevent training instability",
    "Implement learning rate scheduling",
    "Add batch normalization layers",
    "Consider using different activation functions"
])

for i, rec in enumerate(recommendations, 1):
    print(f"   {i}. {rec}")

# --- Issue 7: Quick Fix Script ---
print(f"\n7. QUICK FIX SCRIPT")
print(f"   To implement the most critical fixes, run:")
print(f"   python scripts/fix_data_accuracy.py")

print(f"\n" + "=" * 60)
print(f"DIAGNOSIS COMPLETE")
print(f"=" * 60) 