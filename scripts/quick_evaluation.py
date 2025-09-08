# === quick_evaluation.py (Quick Analysis of Generated Data) ===
import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt

def quick_evaluation():
    """Quick evaluation of the generated synthetic data"""
    
    print("="*60)
    print("QUICK EVALUATION OF MULTI-CONDITIONAL TIMEGAN RESULTS")
    print("="*60)
    
    # Load configuration
    with open('config/timegan_config.json') as f:
        config = json.load(f)
    
    load_conditions = config['load_conditions']
    features = config['features']
    
    print(f"\n[INFO] Load conditions: {load_conditions}")
    print(f"[INFO] Features: {features}")
    
    # Check file sizes
    print(f"\n[INFO] File sizes:")
    data_files = [
        'data/raw_data.csv',
        'data/processed_data.csv', 
        'data/synthetic_timegan_30.csv',
        'data/synthetic_timegan_60.csv',
        'data/synthetic_timegan_90.csv',
        'data/synthetic_data_all.csv'
    ]
    
    for file_path in data_files:
        if os.path.exists(file_path):
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"  {file_path}: {size_mb:.1f} MB")
        else:
            print(f"  {file_path}: NOT FOUND")
    
    # Analyze each load condition
    print(f"\n[INFO] Analyzing synthetic data for each load condition:")
    
    load_stats = {}
    
    for load in load_conditions:
        file_path = f"data/synthetic_timegan_{load}.csv"
        
        if not os.path.exists(file_path):
            print(f"  Load {load}%: File not found")
            continue
            
        try:
            # Read sample of data for analysis
            df = pd.read_csv(file_path, nrows=10000)  # Read first 10k rows
            
            # Calculate statistics
            cpu_mean = df['cpu_util_percent'].mean()
            cpu_std = df['cpu_util_percent'].std()
            cpu_min = df['cpu_util_percent'].min()
            cpu_max = df['cpu_util_percent'].max()
            
            memory_mean = df['memory'].mean()
            power_mean = df['power'].mean()
            
            alignment_error = abs(cpu_mean - load)
            
            load_stats[load] = {
                'cpu_mean': cpu_mean,
                'cpu_std': cpu_std,
                'cpu_range': [cpu_min, cpu_max],
                'memory_mean': memory_mean,
                'power_mean': power_mean,
                'alignment_error': alignment_error,
                'total_rows': len(df)
            }
            
            print(f"\n  Load {load}%:")
            print(f"    CPU: {cpu_mean:.2f}% ± {cpu_std:.2f}% (Target: {load}%)")
            print(f"    CPU Range: [{cpu_min:.2f}, {cpu_max:.2f}]")
            print(f"    Memory: {memory_mean:.2f}%")
            print(f"    Power: {power_mean:.2f}W")
            print(f"    Alignment Error: {alignment_error:.2f}%")
            print(f"    Sample Size: {len(df)} rows")
            
        except Exception as e:
            print(f"  Load {load}%: Error reading file - {e}")
    
    # Overall assessment
    print(f"\n" + "="*60)
    print("OVERALL ASSESSMENT")
    print("="*60)
    
    if load_stats:
        avg_alignment_error = np.mean([stats['alignment_error'] for stats in load_stats.values()])
        max_alignment_error = np.max([stats['alignment_error'] for stats in load_stats.values()])
        
        print(f"Average alignment error: {avg_alignment_error:.2f}%")
        print(f"Maximum alignment error: {max_alignment_error:.2f}%")
        
        if avg_alignment_error < 10:
            print("Status: ✓ EXCELLENT - Low alignment error")
        elif avg_alignment_error < 20:
            print("Status: ✓ GOOD - Acceptable alignment error")
        elif avg_alignment_error < 30:
            print("Status: ⚠ ACCEPTABLE - Moderate alignment error")
        else:
            print("Status: ✗ POOR - High alignment error")
        
        # Check data quality
        print(f"\nData Quality Check:")
        for load, stats in load_stats.items():
            cpu_range = stats['cpu_range']
            if cpu_range[0] >= 0 and cpu_range[1] <= 100:
                print(f"  Load {load}%: ✓ CPU values in valid range")
            else:
                print(f"  Load {load}%: ⚠ CPU values outside valid range")
            
            if stats['memory_mean'] >= 0 and stats['memory_mean'] <= 100:
                print(f"  Load {load}%: ✓ Memory values in valid range")
            else:
                print(f"  Load {load}%: ⚠ Memory values outside valid range")
    
    # Check for evaluation files
    print(f"\n[INFO] Checking for evaluation files:")
    eval_files = [
        'data/load_aware_metrics.csv',
        'data/load_aware_evaluation_summary.png',
        'data/load_comparison.png',
        'data/synthetic_visualization_30.png',
        'data/synthetic_visualization_60.png',
        'data/synthetic_visualization_90.png'
    ]
    
    for file_path in eval_files:
        if os.path.exists(file_path):
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"  {file_path}: {size_mb:.1f} MB")
        else:
            print(f"  {file_path}: NOT FOUND")
    
    # Recommendations
    print(f"\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    if load_stats:
        if avg_alignment_error > 20:
            print("1. Consider increasing conditioning weight in config")
            print("2. Retrain with more epochs")
            print("3. Check data preprocessing for load categorization")
        
        print("4. Run detailed evaluation: python scripts/evaluate_load_aware.py")
        print("5. Generate visualizations: python scripts/generate_timegan.py")
    
    print("6. Test conditional generation: python scripts/test_conditional_generation.py")
    
    return load_stats

if __name__ == "__main__":
    quick_evaluation() 