import numpy as np
import pandas as pd
import tensorflow as tf
import os
import json
from joblib import load

# Load config and models
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

SEQUENCE_LENGTH = config['sequence_length']
FEATURES = config['features']
NOISE_DIM = config['noise_dim']

# Load models
generator = tf.keras.models.load_model('models/timegan_generator.h5')
supervisor = tf.keras.models.load_model('models/timegan_supervisor.h5')
recovery = tf.keras.models.load_model('models/timegan_recovery.h5')

# Generate a small batch
NUM_SAMPLES = 10
load_scaled = 0.5  # 60% load scaled

# Prepare input
load_arr = np.full((NUM_SAMPLES, SEQUENCE_LENGTH, 1), load_scaled)
noise = np.random.normal(size=(NUM_SAMPLES, SEQUENCE_LENGTH, NOISE_DIM - 1))
gen_input = np.concatenate([load_arr, noise], axis=2)

print("=== MODEL OUTPUT DEBUG ===")
print(f"Generator input shape: {gen_input.shape}")
print(f"Generator input range: [{gen_input.min():.4f}, {gen_input.max():.4f}]")

# Generate step by step
h_fake = generator.predict(gen_input)
print(f"\nGenerator output (h_fake) shape: {h_fake.shape}")
print(f"Generator output range: [{h_fake.min():.4f}, {h_fake.max():.4f}]")

h_fake_sup = supervisor.predict(h_fake)
print(f"\nSupervisor output (h_fake_sup) shape: {h_fake_sup.shape}")
print(f"Supervisor output range: [{h_fake_sup.min():.4f}, {h_fake_sup.max():.4f}]")

synthetic = recovery.predict(h_fake_sup)
print(f"\nRecovery output (synthetic) shape: {synthetic.shape}")
print(f"Recovery output range: [{synthetic.min():.4f}, {synthetic.max():.4f}]")

# Check each feature
print(f"\nRecovery output by feature:")
for i, feature in enumerate(FEATURES):
    feature_data = synthetic[:, :, i]
    print(f"{feature}:")
    print(f"  Range: [{feature_data.min():.4f}, {feature_data.max():.4f}]")
    print(f"  Mean: {feature_data.mean():.4f}")
    print(f"  Std: {feature_data.std():.4f}")
    print(f"  Sample values: {feature_data[0, :5]}")

# Test inverse scaling
scaler = load('data/timegan_scaler.save')
synthetic_features = synthetic[..., :len(FEATURES)]
synthetic_flat = synthetic_features.reshape(-1, len(FEATURES))

print(f"\nBefore inverse scaling:")
print(f"Shape: {synthetic_flat.shape}")
print(f"Range: [{synthetic_flat.min():.4f}, {synthetic_flat.max():.4f}]")

inverse_scaled = scaler.inverse_transform(synthetic_flat)
print(f"\nAfter inverse scaling:")
print(f"Shape: {inverse_scaled.shape}")
print(f"Range: [{inverse_scaled.min():.4f}, {inverse_scaled.max():.4f}]")

for i, feature in enumerate(FEATURES):
    feature_data = inverse_scaled[:, i]
    print(f"{feature} (inverse scaled):")
    print(f"  Range: [{feature_data.min():.2f}, {feature_data.max():.2f}]")
    print(f"  Mean: {feature_data.mean():.2f}")
    print(f"  Std: {feature_data.std():.2f}")
    print(f"  Sample values: {feature_data[:5]}") 