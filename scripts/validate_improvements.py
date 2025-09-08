# === validate_improvements.py (Validation Script) ===
import numpy as np
import pandas as pd
import os
import json
import matplotlib.pyplot as plt

print("=" * 60)
print("VALIDATING IMPROVEMENTS")
print("=" * 60)

# Compare original vs improved synthetic data
load_conditions = [30, 60, 90]

print("\nCOMPARISON: Original vs Improved Synthetic Data")
print("-" * 50)

for load in load_conditions:
    print(f"\nLoad {load}%:")
    
    # Original data
    orig_path = f"data/synthetic_timegan_{load}.csv"
    if os.path.exists(orig_path):
        orig_df = pd.read_csv(orig_path)
        orig_cpu_mean = orig_df['cpu_util_percent'].mean()
        orig_cpu_std = orig_df['cpu_util_percent'].std()
        orig_zero_pct = (orig_df['cpu_util_percent'] == 0).mean() * 100
        orig_error = abs(orig_cpu_mean - load)
        
        print(f"  Original: {orig_cpu_mean:.2f}% ± {orig_cpu_std:.2f}% (Error: {orig_error:.2f}%, Zeros: {orig_zero_pct:.1f}%)")
    
    # Improved data
    imp_path = f"data/synthetic_timegan_{load}_improved.csv"
    if os.path.exists(imp_path):
        imp_df = pd.read_csv(imp_path)
        imp_cpu_mean = imp_df['cpu_util_percent'].mean()
        imp_cpu_std = imp_df['cpu_util_percent'].std()
        imp_zero_pct = (imp_df['cpu_util_percent'] == 0).mean() * 100
        imp_error = abs(imp_cpu_mean - load)
        
        print(f"  Improved: {imp_cpu_mean:.2f}% ± {imp_cpu_std:.2f}% (Error: {imp_error:.2f}%, Zeros: {imp_zero_pct:.1f}%)")
        
        if imp_error < orig_error:
            improvement = ((orig_error - imp_error) / orig_error) * 100
            print(f"  IMPROVEMENT: {improvement:.1f}% reduction in error")
        else:
            print(f"  No improvement detected")
    else:
        print(f"  Improved data not found - run generation script first")

print("\n" + "=" * 60)
print("VALIDATION COMPLETE")
print("=" * 60)
