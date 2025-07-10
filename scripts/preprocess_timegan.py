import pandas as pd
import numpy as np
import os
import json
from sklearn.preprocessing import MinMaxScaler
from joblib import dump

# Define paths to config and data files
CONFIG_PATH = os.path.join('config', 'timegan_config.json')    # Path to configuration file
RAW_PATH = os.path.join('data', 'raw_data.csv')                   # Raw CSV time-series data
SEQUENCE_PATH = os.path.join('data', 'timegan_sequences.npy') #Output .npy file for sequences
SCALER_PATH = os.path.join('data', 'timegan_scaler.save')         # File to save the feature scaler

# Load configuration values
with open(CONFIG_PATH) as f:
    config = json.load(f)

SEQUENCE_LENGTH = config['sequence_length']               # Number of time steps per sequence
FEATURES = config['features']                                # List of feature column names
LOAD_CONDITION = config.get('load_condition', 60.0) #Default conditioning value (e.g., CPU load)

# Step 1: Load and sort the raw data
print('[INFO] Loading raw data...')
df = pd.read_csv(RAW_PATH)
df['timestamp'] = pd.to_datetime(df['timestamp'])  #  Convert timestamp column to datetime type for proper time operations
df = df.sort_values(by='timestamp')                #  Ensure data is sorted chronologically (important for time-series modeling)
df.set_index('timestamp', inplace=True)            #  Set timestamp as index so we can resample the data based on time intervals

# Step 2: Resample to 30-minute intervals and interpolate missing values
print('[INFO] Resampling to 30-minute intervals...')
#  Resample the data to uniform 30-minute intervals so that each row is equally spaced in time
# This is important because TimeGAN assumes equal spacing between time steps
#  We take the mean of values within each 30-minute window
#  Interpolate missing values to fill gaps caused by resampling where no data point existed
df = df.resample('30T').mean().interpolate()


# Step 3: Scale feature values between 0 and 1
print('[INFO] Scaling features...')
scaler = MinMaxScaler()
df[FEATURES] = scaler.fit_transform(df[FEATURES])                 # Normalize selected features
dump(scaler, SCALER_PATH)                                         # Save the scaler
print(f'[INFO] Scaler saved to {SCALER_PATH}')

# Scale the load condition using the same scaler as cpu_util_percent
# We only care about the first feature (cpu_util_percent)
load_col_scaled = scaler.transform([[LOAD_CONDITION, df['memory'].mean(), df['power'].mean()]])[0][0]

# Step 4: Generate overlapping sequences with conditioning
print('[INFO] Creating sequences with load condition...')
data = df[FEATURES].values                                        # Extract feature matrix
sequences = []

for i in range(len(data) - SEQUENCE_LENGTH + 1):
    seq = data[i:i+SEQUENCE_LENGTH]                           # Extract a window of features
    load_col = np.full((SEQUENCE_LENGTH, 1), load_col_scaled)  # Use scaled value
    seq_cond = np.concatenate([seq, load_col], axis=1)         # Append condition to features
    sequences.append(seq_cond)                                 # Save sequence

# Step 5: Save sequences as .npy file
sequences = np.array(sequences)                          # Convert list to 3D NumPy array
np.save(SEQUENCE_PATH, sequences)                                 # Save for model input
print(f'[INFO] Saved {sequences.shape[0]} conditional sequences to {SEQUENCE_PATH}')
