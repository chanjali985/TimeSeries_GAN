# === main.py (Full TimeGAN pipeline controller) ===
import subprocess
import os

# Directories
ROOT_DIR = os.getcwd()
SCRIPT_DIR = os.path.join(ROOT_DIR, "scripts")

# --- Primary pipeline scripts ---
scripts = [
    ("preprocess_timegan.py", []),
    ("train_timegan.py", []),
    ("generate_timegan.py", []),
    ("smooth_synthetic_output.py", []),  # <-- Added smoothing step
    ("evaluate_load_aware.py", []),  # <-- Added load-aware evaluation
    ("analyze_data_quality.py", [])
]

print("\n[PIPELINE] Starting Multi-Conditional TimeGAN pipeline...\n")

for script, args in scripts:
    script_path = os.path.join(SCRIPT_DIR, script)
    print(f"[RUN] {script} {' '.join(args)}")
    try:
        subprocess.run(["python3", script_path] + args, check=True)
        print(f"[DONE] {script}\n")
    except subprocess.CalledProcessError:
        print(f"[FAIL] Error while executing {script}")
        break

# --- Summary ---
print("[INFO] Multi-Conditional TimeGAN pipeline complete.")
print("[INFO] Generated synthetic data for multiple load conditions:")
print("  - data/synthetic_timegan_30.csv (Low load)")
print("  - data/synthetic_timegan_60.csv (Medium load)")
print("  - data/synthetic_timegan_90.csv (High load)")
print("  - data/synthetic_data_all.csv (Combined)")
print("\n[INFO] Evaluation results:")
print("  - data/load_aware_metrics.csv (Detailed metrics)")
print("  - data/load_aware_evaluation_summary.png (Summary plots)")
print("  - data/load_comparison.png (Load comparison)")
print("\n[INFO] Individual load visualizations:")
print("  - data/synthetic_visualization_*.png (Per-load analysis)")
print("  - data/load_*_comparison.png (Real vs Synthetic)")
