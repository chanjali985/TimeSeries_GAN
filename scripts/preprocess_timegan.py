import pandas as pd
import numpy as np
import os
import json
from sklearn.preprocessing import MinMaxScaler
from joblib import dump
import warnings
warnings.filterwarnings('ignore')

# --- Configuration Paths ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
RAW_PATH = os.path.join('data', 'raw_data.csv')
SEQUENCE_PATH = os.path.join('data', 'timegan_sequences.npy')
SCALER_PATH = os.path.join('data', 'timegan_scaler.save')

# --- Load configuration ---
with open(CONFIG_PATH) as f:
    config = json.load(f)

SEQUENCE_LENGTH = config['sequence_length']
FEATURES = config['features']
LOAD_CONDITIONS = config['load_conditions']
SAMPLES_PER_LOAD = config['training']['samples_per_load']

# --- Load data ---
print('[INFO] Loading raw data...')
df = pd.read_csv(RAW_PATH)
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values(by='timestamp')
df.set_index('timestamp', inplace=True)

# --- Filter invalid rows ---
print('[INFO] Filtering out invalid or corrupted values...')
pre_drop = len(df)
df = df[
    (df['cpu_util_percent'].between(0, 100)) &
    (df['memory'].between(0, 100)) &
    (df['power'].between(0, 500))
]
print(f'[INFO] Dropped {pre_drop - len(df)} rows due to filtering.')

# --- Resample if needed ---
if (df.index.to_series().diff().dt.total_seconds().dropna() != 60).any():
    print('[INFO] Resampling to 1-minute intervals...')
    df = df.resample('1T').mean().interpolate()
else:
    print('[INFO] Data already at 1-minute intervals.')

# --- Normalize features ---
print('[INFO] Scaling features...')
scaler = MinMaxScaler()
df[FEATURES] = scaler.fit_transform(df[FEATURES])
dump(scaler, SCALER_PATH)
print(f'[INFO] Scaler saved to {SCALER_PATH}')

# Log feature ranges
for feature in FEATURES:
    print(f'[INFO] {feature} scaled range: min={df[feature].min():.4f}, max={df[feature].max():.4f}')

# --- Save processed data ---
processed_csv_path = os.path.join('data', 'processed_data.csv')
if 'machine_id' in df.columns:
    df.reset_index()[['timestamp', 'machine_id'] + FEATURES].to_csv(processed_csv_path, index=False)
else:
    df.reset_index()[['timestamp'] + FEATURES].to_csv(processed_csv_path, index=False)
print(f'[INFO] Processed data saved to {processed_csv_path}')

# --- Create load-aware sequences ---
print('[INFO] Creating load-aware sequences...')
def create_sequences_by_load(data, load_conditions, sequence_length):
    sequences_by_load = {load: [] for load in load_conditions}
    if 'machine_id' in data.columns:
        groups = data.groupby('machine_id')
    else:
        groups = [('global', data)]
    
    for _, group in groups:
        group = group.sort_index()
        if len(group) < sequence_length:
            continue
        data_values = group[FEATURES].values
        for i in range(len(data_values) - sequence_length + 1):
            seq = data_values[i:i + sequence_length]
            avg_cpu_load = np.mean(seq[:, 0]) * 100  # Convert to percentage
            target_load = min(load_conditions, key=lambda x: abs(x - avg_cpu_load))
            load_condition = np.full((sequence_length, 1), target_load / 100.0)
            seq_with_load = np.concatenate([seq, load_condition], axis=1)
            sequences_by_load[target_load].append(seq_with_load)
    
    return sequences_by_load

sequences_by_load = create_sequences_by_load(df, LOAD_CONDITIONS, SEQUENCE_LENGTH)

# --- Balance sequences ---
print('[INFO] Balancing sequences across load conditions...')
balanced_sequences = []
load_stats = {}
for load in LOAD_CONDITIONS:
    sequences = sequences_by_load.get(load, [])
    print(f'[INFO] Load {load}%: {len(sequences)} sequences')
    if len(sequences) == 0:
        print(f'[WARNING] No sequences for load {load}%. Consider adjusting data or load conditions.')
        continue
    if len(sequences) > SAMPLES_PER_LOAD:
        indices = np.random.choice(len(sequences), SAMPLES_PER_LOAD, replace=False)
        sequences = [sequences[i] for i in indices]
    elif len(sequences) < SAMPLES_PER_LOAD:
        repeat_factor = (SAMPLES_PER_LOAD // len(sequences)) + 1
        sequences = sequences * repeat_factor
        sequences = sequences[:SAMPLES_PER_LOAD]
    load_stats[load] = len(sequences)
    balanced_sequences.extend(sequences)

balanced_sequences = np.array(balanced_sequences, dtype=np.float32)
np.random.shuffle(balanced_sequences)
print(f'[INFO] Final balanced dataset: {len(balanced_sequences)} sequences')
for load, count in load_stats.items():
    print(f'[INFO] Load {load}%: {count} sequences')

# --- Save sequences ---
np.save(SEQUENCE_PATH, balanced_sequences)
print(f'[INFO] Saved {balanced_sequences.shape[0]} load-aware sequences to {SEQUENCE_PATH}')