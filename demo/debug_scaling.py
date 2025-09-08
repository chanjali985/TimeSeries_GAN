import numpy as np
import pandas as pd
from joblib import load
import os

# Load the scaler
scaler_path = os.path.join('data', 'timegan_scaler.save')
scaler = load(scaler_path)

print("=== SCALER DEBUG ===")
print(f"Scaler data_min_: {scaler.data_min_}")
print(f"Scaler data_max_: {scaler.data_max_}")
print(f"Scaler scale_: {scaler.scale_}")
print(f"Scaler data_range_: {scaler.data_range_}")

# Load some real data to test
raw_data = pd.read_csv('data/raw_data.csv')
print(f"\nRaw data shape: {raw_data.shape}")
print(f"Raw data columns: {list(raw_data.columns)}")

# Test scaling and inverse scaling
test_data = raw_data[['cpu_util_percent', 'memory', 'power']].head(5)
print(f"\nTest data (original):")
print(test_data)

# Scale
scaled_data = scaler.transform(test_data)
print(f"\nTest data (scaled):")
print(scaled_data)

# Inverse scale
inverse_data = scaler.inverse_transform(scaled_data)
print(f"\nTest data (inverse scaled):")
print(inverse_data)

# Check if they match
print(f"\nOriginal vs Inverse scaled (should be identical):")
print("CPU:", np.allclose(test_data['cpu_util_percent'], inverse_data[:, 0]))
print("Memory:", np.allclose(test_data['memory'], inverse_data[:, 1]))
print("Power:", np.allclose(test_data['power'], inverse_data[:, 2]))

# Load synthetic data to see what's happening
syn_data = pd.read_csv('data/synthetic_data_low.csv')
print(f"\nSynthetic data sample:")
print(syn_data[['cpu_util_percent', 'memory', 'power']].head(10))

# Check if synthetic data is already scaled
print(f"\nSynthetic data ranges:")
print(f"CPU: [{syn_data['cpu_util_percent'].min():.2f}, {syn_data['cpu_util_percent'].max():.2f}]")
print(f"Memory: [{syn_data['memory'].min():.2f}, {syn_data['memory'].max():.2f}]")
print(f"Power: [{syn_data['power'].min():.2f}, {syn_data['power'].max():.2f}]") 