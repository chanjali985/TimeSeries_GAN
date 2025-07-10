import numpy as np
import pandas as pd
import os
import json
from joblib import load
import tensorflow as tf
import argparse

CONFIG_PATH = os.path.join('config', 'timegan_config.json')
SCALER_PATH = os.path.join('data', 'timegan_scaler.save')
GENERATOR_PATH = os.path.join('models', 'timegan_generator.h5')
SUPERVISOR_PATH = os.path.join('models', 'timegan_supervisor.h5')
RECOVERY_PATH = os.path.join('models', 'timegan_recovery.h5')
OUTPUT_PATH = os.path.join('data', 'synthetic_timegan.csv')

with open(CONFIG_PATH) as f:
    config = json.load(f)
SEQUENCE_LENGTH = config['sequence_length']
FEATURES = config['features']
NOISE_DIM = config['noise_dim']
NUM_SYNTHETIC = 1000  # Number of synthetic sequences to generate

scaler = load(SCALER_PATH)
generator = tf.keras.models.load_model(GENERATOR_PATH)
supervisor = tf.keras.models.load_model(SUPERVISOR_PATH)
recovery = tf.keras.models.load_model(RECOVERY_PATH)

# --- Add argument for target load ---
parser = argparse.ArgumentParser()
parser.add_argument('--load', type=float, default=60.0, help='Desired cpu_util_percent for synthetic data')
args = parser.parse_args()
desired_load = args.load

# --- Prepare conditional input ---
# Assume the first feature is cpu_util_percent (the load)
# Create a (NUM_SYNTHETIC, SEQUENCE_LENGTH, 1) array with the scaled load value
load_arr = np.full((NUM_SYNTHETIC, SEQUENCE_LENGTH, 1), desired_load)
# Scale using the scaler for the first feature only
# We'll use the scaler's min/max for the first feature
# If scaler is a MinMaxScaler, we can use scaler.data_min_ and scaler.data_max_
if hasattr(scaler, 'data_min_'):
    min_load = scaler.data_min_[0]
    max_load = scaler.data_max_[0]
    load_scaled = (desired_load - min_load) / (max_load - min_load)
else:
    # fallback: use transform on a dummy array
    dummy = np.zeros((1, len(FEATURES)))
    dummy[0, 0] = desired_load
    load_scaled = scaler.transform(dummy)[0, 0]
load_arr_scaled = np.full((NUM_SYNTHETIC, SEQUENCE_LENGTH, 1), load_scaled)

# --- Prepare noise for the other features ---
# If you want to condition only on load, noise_dim = len(FEATURES) - 1
noise_dim = NOISE_DIM - 1
noise = np.random.normal(size=(NUM_SYNTHETIC, SEQUENCE_LENGTH, noise_dim))

# --- Concatenate load and noise to form generator input ---
gen_input = np.concatenate([load_arr_scaled, noise], axis=2)  # shape: (NUM_SYNTHETIC, SEQUENCE_LENGTH, NOISE_DIM)

print(f'[INFO] Generating synthetic sequences for load {desired_load}%...')
h_fake = generator.predict(gen_input)
h_fake_sup = supervisor.predict(h_fake)
synthetic = recovery.predict(h_fake_sup)

# Denormalize
synthetic_flat = scaler.inverse_transform(synthetic.reshape(-1, len(FEATURES)))
syn_df = pd.DataFrame(synthetic_flat, columns=FEATURES)

# --- DIAGNOSTIC: Print synthetic stats after inverse transform ---
print('--- Synthetic Data After Inverse Transform ---')
print(syn_df.describe())

# --- CLIP OUTPUTS TO REALISTIC RANGES ---
# Load a sample of real data to get min/max for memory and power
try:
    real_df = pd.read_csv('data/processed_data.csv', nrows=10000)
    mem_min, mem_max = real_df['memory'].min(), real_df['memory'].max()
    pow_min, pow_max = real_df['power'].min(), real_df['power'].max()
except Exception as e:
    print('[WARN] Could not load real data for min/max, using defaults.')
    mem_min, mem_max = 0, 1000
    pow_min, pow_max = 0, 1000

syn_df['cpu_util_percent'] = syn_df['cpu_util_percent'].clip(0, 100)
syn_df['memory'] = syn_df['memory'].clip(mem_min, mem_max)
syn_df['power'] = syn_df['power'].clip(pow_min, pow_max)

# Add sequence and time indices for clarity
syn_df['sequence_id'] = np.repeat(np.arange(NUM_SYNTHETIC), SEQUENCE_LENGTH)
syn_df['time_step'] = np.tile(np.arange(SEQUENCE_LENGTH), NUM_SYNTHETIC)

syn_df.to_csv(OUTPUT_PATH, index=False)
print(f'[INFO] Saved synthetic sequences to {OUTPUT_PATH}') 