import pandas as pd
import matplotlib.pyplot as plt

# Load real and synthetic data
real_path = 'data/processed_data.csv'
syn_path = 'data/synthetic_timegan.csv'

# Load all columns, then select relevant ones
real = pd.read_csv(real_path)
syn = pd.read_csv(syn_path)

real = real[['cpu_util_percent', 'memory', 'power']]
syn = syn[['cpu_util_percent', 'memory', 'power']]

print('--- Real Data Statistics ---')
print(real.describe())
print('\n--- Synthetic Data Statistics ---')
print(syn.describe())

# Plot histograms for each feature
features = ['cpu_util_percent', 'memory', 'power']
for feat in features:
    plt.figure(figsize=(8,4))
    plt.hist(real[feat], bins=50, alpha=0.5, label='Real', density=True)
    plt.hist(syn[feat], bins=50, alpha=0.5, label='Synthetic', density=True)
    plt.title(f'Distribution of {feat}')
    plt.xlabel(feat)
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.show() 