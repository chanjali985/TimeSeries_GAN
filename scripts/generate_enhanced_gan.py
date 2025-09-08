# === generate_enhanced_gan.py ===
import numpy as np
import pandas as pd
import os
import json
from tensorflow.keras.models import load_model
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

print("=" * 60)
print("ENHANCED GAN GENERATION")
print("=" * 60)

# Load configuration
with open('config/timegan_config.json') as f:
    config = json.load(f)

features = config['features']
seq_len = config['sequence_length']
noise_dim = config['noise_dim']
load_conditions = config['load_conditions']

# Load enhanced models
print("Loading enhanced models...")
generator = load_model('models/timegan_generator_enhanced.h5', compile=False)
supervisor = load_model('models/timegan_supervisor_enhanced.h5', compile=False)
recovery = load_model('models/timegan_recovery_enhanced.h5', compile=False)

def generate_enhanced_sequences(load_percent, num_samples=8000):
    """Generate sequences with enhanced conditioning"""
    print(f"Generating {num_samples} sequences for load {load_percent}%")
    
    # Prepare input
    z = np.random.normal(size=(num_samples, seq_len, noise_dim))
    cond = np.full((num_samples, seq_len, 1), load_percent / 100.0)
    gen_input = np.concatenate([cond, z], axis=-1)

    # Generate
    h_fake = generator.predict(gen_input, verbose=0)
    h_fake_sup = supervisor.predict(h_fake, verbose=0)
    generated = recovery.predict(h_fake_sup, verbose=0)

    # Denormalize
    generated_real = generated[:, :, :len(features)]
    denormalized = generated_real * np.array([100.0, 100.0, 300.0])

    return denormalized

# Generate for all loads
all_dfs = []
load_results = {}

print("\nGenerating enhanced synthetic data...")

for load in load_conditions:
    print(f"\nProcessing load {load}%")
    
    # Generate data
    synthetic = generate_enhanced_sequences(load, num_samples=8000)
    
    # Evaluate quality
    cpu_means = np.mean(synthetic[:, :, 0], axis=1)
    actual_mean = np.mean(cpu_means)
    actual_std = np.std(cpu_means)
    
    print(f"  Generated CPU: {actual_mean:.2f}% ± {actual_std:.2f}% (Target: {load}%)")
    print(f"  Load alignment error: {abs(actual_mean - load):.2f}%")
    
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

    # Save
    path = f"data/synthetic_gan_{load}.csv"
    df.to_csv(path, index=False)
    print(f"  Saved to {path}")

    all_dfs.append(df)

# Combine and save
all_df = pd.concat(all_dfs, ignore_index=True)
all_df.to_csv("data/synthetic_data_gan_all.csv", index=False)
print(f"\nCombined data saved: data/synthetic_data_gan_all.csv")

# Summary
print("\nFinal Results:")
for load, results in load_results.items():
    error = abs(results['mean'] - load)
    print(f"Load {load}%: {results['mean']:.2f}% ± {results['std']:.2f}% (Error: {error:.2f}%)")

print("\nEnhanced GAN generation completed!")
