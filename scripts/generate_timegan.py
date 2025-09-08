import numpy as np
import pandas as pd
import os
import json
from tensorflow.keras.models import load_model
from datetime import datetime, timedelta
from joblib import load
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import acf

# --- Load Config ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

features = config['features']
seq_len = config['sequence_length']
noise_dim = config['noise_dim']
load_conditions = config['load_conditions']

# --- Load Models and Scaler ---
print("[INFO] Loading trained models...")
generator = load_model('models/timegan_generator_best.h5', compile=False)
supervisor = load_model('models/timegan_supervisor.h5', compile=False)
recovery = load_model('models/timegan_recovery.h5', compile=False)
scaler = load('data/timegan_scaler.save')

# --- Generate Synthetic Sequences ---
def generate_synthetic_sequences(load_percent, num_samples=10000, temperature=0.8):
    print(f"[INFO] Generating {num_samples} sequences for load {load_percent}%")
    z = np.random.normal(size=(num_samples, seq_len, noise_dim)) * temperature
    cond = np.full((num_samples, seq_len, 1), load_percent / 100.0)
    gen_input = np.concatenate([cond, z], axis=-1)
    h_fake = generator.predict(gen_input, batch_size=64, verbose=0)
    h_fake_sup = supervisor.predict(h_fake, batch_size=64, verbose=0)
    generated = recovery.predict(h_fake_sup, batch_size=64, verbose=0)
    generated_real = generated[:, :, :len(features)]
    unscaled = scaler.inverse_transform(generated_real.reshape(-1, len(features)))
    return unscaled.reshape(num_samples, seq_len, len(features))

# --- Evaluate Load Alignment ---
def evaluate_load_alignment(synthetic_data, target_load):
    cpu_means = np.mean(synthetic_data[:, :, 0], axis=1)
    actual_mean = np.mean(cpu_means)
    actual_std = np.std(cpu_means)
    print(f"[INFO] Target load: {target_load}% | Actual: {actual_mean:.2f}% ± {actual_std:.2f}% | Error: {abs(actual_mean - target_load):.2f}%")
    return actual_mean, actual_std

# --- Create Visualizations ---
def create_visualizations(synthetic_data, target_load, save_path_prefix):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    cpu_data = synthetic_data[:, :, 0].flatten()
    axes[0, 0].hist(cpu_data, bins=50, alpha=0.7, label=f'Load {target_load}%')
    axes[0, 0].axvline(target_load, color='red', linestyle='--', label=f'Target: {target_load}%')
    axes[0, 0].set_xlabel('CPU Utilization (%)')
    axes[0, 0].set_title(f'CPU Distribution - Load {target_load}%')
    axes[0, 0].legend()
    
    memory_data = synthetic_data[:, :, 1].flatten()
    axes[0, 1].hist(memory_data, bins=50, alpha=0.7, color='orange')
    axes[0, 1].set_xlabel('Memory Utilization (%)')
    axes[0, 1].set_title('Memory Distribution')
    
    power_data = synthetic_data[:, :, 2].flatten()
    axes[1, 0].hist(power_data, bins=50, alpha=0.7, color='green')
    axes[1, 0].set_xlabel('Power Consumption (W)')
    axes[1, 0].set_title('Power Distribution')
    
    sample_seq = synthetic_data[0]
    time_steps = np.arange(seq_len)
    axes[1, 1].plot(time_steps, sample_seq[:, 0], label='CPU')
    axes[1, 1].plot(time_steps, sample_seq[:, 1], label='Memory')
    axes[1, 1].plot(time_steps, sample_seq[:, 2], label='Power')
    axes[1, 1].set_xlabel('Time Steps')
    axes[1, 1].set_title('Sample Time Series')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path_prefix}_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Autocorrelation plot
    cpu_acf = acf(synthetic_data[0, :, 0], nlags=20, fft=True)
    plt.figure(figsize=(8, 4))
    plt.plot(cpu_acf, marker='o', label='Synthetic CPU ACF')
    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.xlabel('Lag')
    plt.ylabel('Autocorrelation')
    plt.title(f'CPU Autocorrelation - Load {target_load}%')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_path_prefix}_acf.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Visualizations saved to {save_path_prefix}_*.png")

# --- Generate Data ---
all_dfs = []
load_results = {}
for load in load_conditions:
    synthetic = generate_synthetic_sequences(load, num_samples=10000)
    actual_mean, actual_std = evaluate_load_alignment(synthetic, load)
    load_results[load] = {'mean': actual_mean, 'std': actual_std}
    
    num_samples = synthetic.shape[0]
    df = pd.DataFrame(synthetic.reshape(-1, synthetic.shape[2]), columns=features)
    df['sequence_id'] = np.repeat(np.arange(num_samples), seq_len)
    df['time_step'] = np.tile(np.arange(seq_len), num_samples)
    df['timestamp'] = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(len(df))]
    df['load_level'] = load
    df['cpu_util_percent'] = df['cpu_util_percent'].clip(0, 100)
    df['memory'] = df['memory'].clip(0, 99.99)
    df['power'] = df['power'].clip(120, 458.81)
    
    path = f"data/synthetic_timegan_{load}.csv"
    df.to_csv(path, index=False)
    print(f"[INFO] Saved synthetic data to {path}")
    
    create_visualizations(synthetic, load, f"data/synthetic_{load}")
    all_dfs.append(df)

# --- Combine and Analyze ---
all_df = pd.concat(all_dfs, ignore_index=True)
all_df.to_csv("data/synthetic_data_all.csv", index=False)
print(f"[INFO] Combined synthetic data saved to data/synthetic_data_all.csv")

print("\n[INFO] Load Alignment Summary:")
for load, results in load_results.items():
    error = abs(results['mean'] - load)
    print(f"Load {load}%: Generated {results['mean']:.2f}% ± {results['std']:.2f}% (Error: {error:.2f}%)")