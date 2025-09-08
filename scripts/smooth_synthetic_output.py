import pandas as pd
import os

def smooth_features(input_path, output_path, window_size=5):
    df = pd.read_csv(input_path)

    smoothed = []
    for seq_id in df['sequence_id'].unique():
        sub = df[df['sequence_id'] == seq_id].copy()
        for col in ['cpu_util_percent', 'memory', 'power']:
            sub[col] = sub[col].rolling(window=window_size, min_periods=1, center=True).mean()
        smoothed.append(sub)

    smoothed_df = pd.concat(smoothed, ignore_index=True)
    smoothed_df.to_csv(output_path, index=False)
    print(f"[INFO] Smoothed data saved to {output_path}")

# Example usage
if __name__ == "__main__":
    for load in [30, 60, 90]:
        in_file = f"data/synthetic_timegan_{load}.csv"
        out_file = f"data/synthetic_timegan_{load}_smooth.csv"
        smooth_features(in_file, out_file) 