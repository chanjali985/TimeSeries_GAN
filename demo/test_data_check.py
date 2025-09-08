import os
import pandas as pd

# Check if synthetic data files exist
syn_files = {
    'low': 'data/synthetic_data_low.csv',
    'sustainable': 'data/synthetic_data_sustainable.csv', 
    'peak': 'data/synthetic_data_peak.csv'
}

print("Checking synthetic data files:")
for load_type, file_path in syn_files.items():
    if os.path.exists(file_path):
        print(f"✓ {load_type}: {file_path}")
        # Check data content
        df = pd.read_csv(file_path)
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {list(df.columns)}")
        print(f"  - Memory range: [{df['memory'].min():.2f}, {df['memory'].max():.2f}]")
        print(f"  - Power range: [{df['power'].min():.2f}, {df['power'].max():.2f}]")
        print(f"  - CPU range: [{df['cpu_util_percent'].min():.2f}, {df['cpu_util_percent'].max():.2f}]")
    else:
        print(f"✗ {load_type}: {file_path} - NOT FOUND")

print("\nChecking raw data:")
if os.path.exists('data/raw_data.csv'):
    print("✓ Raw data exists")
    df_raw = pd.read_csv('data/raw_data.csv')
    print(f"  - Shape: {df_raw.shape}")
    print(f"  - Columns: {list(df_raw.columns)}")
else:
    print("✗ Raw data not found") 