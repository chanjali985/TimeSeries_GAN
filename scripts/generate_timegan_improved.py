# === generate_timegan_improved.py (Improved TimeGAN Generation) ===
import numpy as np
import pandas as pd
import os
import json
from tensorflow.keras.models import load_model
from datetime import datetime, timedelta
from joblib import load
import matplotlib.pyplot as plt
import seaborn as sns

# --- Load Config ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

features = config['features']
seq_len = config['sequence_length']
noise_dim = config['noise_dim']
load_conditions = config['load_conditions']

# --- Load Enhanced Models ---
print("[INFO] Loading enhanced models...")
model_suffix = "_enhanced" if os.path.exists('models/timegan_generator_enhanced.h5') else ""
generator = load_model(f'models/timegan_generator{model_suffix}.h5', compile=False)
supervisor = load_model(f'models/timegan_supervisor{model_suffix}.h5', compile=False)
recovery = load_model(f'models/timegan_recovery{model_suffix}.h5', compile=False)

# --- Load Scaler ---
scaler = load('data/timegan_scaler.save')

def generate_synthetic_sequences_improved(load_percent, num_samples=8000, temperature=0.8):
    """Generate synthetic sequences with improved conditioning"""
    print(f"[INFO] Generating {num_samples} sequences for load {load_percent}%")
    
    # Use lower temperature for more focused generation
    z = np.random.normal(size=(num_samples, seq_len, noise_dim)) * temperature
    cond = np.full((num_samples, seq_len, 1), load_percent / 100.0)
    gen_input = np.concatenate([cond, z], axis=-1)

    # Generate with multiple attempts for better quality
    best_generated = None
    best_score = float('inf')
    
    for attempt in range(3):
        h_fake = generator.predict(gen_input, verbose=0)
        h_fake_sup = supervisor.predict(h_fake, verbose=0)
        generated = recovery.predict(h_fake_sup, verbose=0)
        
        # Evaluate quality
        generated_real = generated[:, :, :len(features)]
        unscaled = scaler.inverse_transform(generated_real.reshape(-1, len(features)))
        unscaled = unscaled.reshape(num_samples, seq_len, len(features))
        
        # Calculate score based on load alignment and diversity
        cpu_means = np.mean(unscaled[:, :, 0], axis=1)
        load_error = np.mean(np.abs(cpu_means - load_percent))
        diversity = np.std(cpu_means)
        zero_percentage = (unscaled[:, :, 0] == 0).mean()
        
        score = load_error + (1 - diversity/50) + zero_percentage
        
        if score < best_score:
            best_score = score
            best_generated = unscaled
    
    return best_generated

def post_process_synthetic_data(synthetic_data, target_load):
    """Post-process synthetic data to improve load alignment"""
    # Apply load-aware filtering
    cpu_means = np.mean(synthetic_data[:, :, 0], axis=1)
    
    # Keep sequences that are reasonably close to target
    load_tolerance = 15  # Allow 15% deviation
    good_indices = np.where(np.abs(cpu_means - target_load) <= load_tolerance)[0]
    
    if len(good_indices) > 0:
        filtered_data = synthetic_data[good_indices]
        print(f"[INFO] Filtered to {len(filtered_data)} sequences within {load_tolerance}% of target")
        return filtered_data
    else:
        print(f"[WARN] No sequences within tolerance, using all data")
        return synthetic_data

# --- Generate for Multiple Loads ---
all_dfs = []
load_results = {}

print("[INFO] Starting improved synthetic data generation...")

for load in load_conditions:
    print(f"\n[INFO] Generating synthetic data for load {load}%")
    
    # Generate synthetic data
    synthetic = generate_synthetic_sequences_improved(load, num_samples=10000)
    
    # Post-process
    synthetic = post_process_synthetic_data(synthetic, load)
    
    # Evaluate load alignment
    cpu_means = np.mean(synthetic[:, :, 0], axis=1)
    actual_mean = np.mean(cpu_means)
    actual_std = np.std(cpu_means)
    
    print(f"[INFO] Target load: {load}%")
    print(f"[INFO] Actual mean CPU: {actual_mean:.2f}% ± {actual_std:.2f}%")
    print(f"[INFO] Load alignment error: {abs(actual_mean - load):.2f}%")
    
    load_results[load] = {'mean': actual_mean, 'std': actual_std}
    
    # Create DataFrame
    num_samples = synthetic.shape[0]
    df = pd.DataFrame(synthetic.reshape(-1, synthetic.shape[2]), columns=features)
    df['sequence_id'] = np.repeat(np.arange(num_samples), seq_len)
    df['time_step'] = np.tile(np.arange(seq_len), num_samples)
    df['timestamp'] = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(len(df))]
    df['load_level'] = load
    df['target_load'] = load

    # Clip to realistic bounds
    df['cpu_util_percent'] = df['cpu_util_percent'].clip(0, 100)
    df['memory'] = df['memory'].clip(0, 99.99)
    df['power'] = df['power'].clip(120, 458.81)

    # Save individual load file
    path = f"data/synthetic_timegan_{load}_improved.csv"
    df.to_csv(path, index=False)
    print(f"[INFO] Saved improved synthetic data for load {load}% to {path}")

    all_dfs.append(df)

# --- Combine and Save All Data ---
all_df = pd.concat(all_dfs, ignore_index=True)
all_df.to_csv("data/synthetic_data_all_improved.csv", index=False)
print(f"\n[INFO] Saved all improved synthetic data to data/synthetic_data_all_improved.csv")

# --- Summary Statistics ---
print("\n[INFO] Summary statistics of improved synthetic data:")
summary_stats = all_df.groupby("load_level")[features].describe()
print(summary_stats.loc[:, (slice(None), ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max'])])

# --- Load Alignment Analysis ---
print("\n[INFO] Load Alignment Analysis:")
for load, results in load_results.items():
    error = abs(results['mean'] - load)
    print(f"Load {load}%: Generated {results['mean']:.2f}% ± {results['std']:.2f}% (Error: {error:.2f}%)")

print("\n[INFO] Improved synthetic data generation completed!")
