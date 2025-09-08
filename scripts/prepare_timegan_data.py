# === prepare_timegan_data.py ===
import numpy as np
import pandas as pd
import os
import json
from sklearn.preprocessing import MinMaxScaler
from joblib import dump

CONFIG_PATH = os.path.join('config', 'timegan_config.json')
RAW_PATH = os.path.join('data', 'raw_data.csv')
SEQUENCE_PATH = os.path.join('data', 'timegan_sequences.npy')
SCALER_PATH = os.path.join('data', 'timegan_scaler.save')

with open(CONFIG_PATH) as f:
    config = json.load(f)

SEQUENCE_LENGTH = config['sequence_length']
FEATURES = config['features']
LOAD_CONDITIONS = config['load_conditions']

print('[INFO] Loading raw data...')
df = pd.read_csv(RAW_PATH)
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values(by='timestamp')
df.set_index('timestamp', inplace=True)

# Clean data
print('[INFO] Cleaning data...')
df = df[(df['cpu_util_percent'].between(0, 100)) & (df['memory'].between(0, 100)) & (df['power'].between(0, 500))]
df = df.dropna(subset=FEATURES)

# Scale features
print('[INFO] Scaling features...')
scaler = MinMaxScaler()
df[FEATURES] = scaler.fit_transform(df[FEATURES])
dump(scaler, SCALER_PATH)

# Create load-aware sequences
print('[INFO] Creating load-aware sequences...')
def create_sequences_by_load(data, load_conditions, sequence_length):
    sequences_by_load = {load: [] for load in load_conditions}
    for _, group in data.groupby('machine_id') if 'machine_id' in data.columns else [('global', data)]:
        group = group.sort_index()
        if len(group) < sequence_length:
            continue
        data_values = group[FEATURES].values
        for i in range(len(data_values) - sequence_length + 1):
            seq = data_values[i:i + sequence_length]
            avg_cpu_load = np.mean(seq[:, 0])
            target_load = min(load_conditions, key=lambda l: abs(avg_cpu_load - l/100.0))
            load_condition = np.full((sequence_length, 1), target_load/100.0)
            seq_with_load = np.concatenate([seq, load_condition], axis=1)
            sequences_by_load[target_load].append(seq_with_load)
    return sequences_by_load

sequences_by_load = create_sequences_by_load(df, LOAD_CONDITIONS, SEQUENCE_LENGTH)

# Balance and combine
balanced_sequences = []
SAMPLES_PER_LOAD = min(len(sequences_by_load[l]) for l in LOAD_CONDITIONS)
for load in LOAD_CONDITIONS:
    seqs = sequences_by_load[load]
    if len(seqs) > SAMPLES_PER_LOAD:
        seqs = np.random.choice(seqs, SAMPLES_PER_LOAD, replace=False)
    balanced_sequences.extend(seqs)

balanced_sequences = np.array(balanced_sequences, dtype=np.float32)
np.random.shuffle(balanced_sequences)
np.save(SEQUENCE_PATH, balanced_sequences)
print(f'[INFO] Saved {len(balanced_sequences)} sequences to {SEQUENCE_PATH}') 