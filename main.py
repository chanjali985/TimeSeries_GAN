import subprocess
import os

# Set base script directory
SCRIPT_DIR = os.path.join(os.getcwd(), "scripts")

# Define script paths (updated to use generate_timegan.py with --load 60)
scripts = [
    ("preprocess.py", []),
    ("train_timegan.py", []),
    ("generate_timegan.py", ["--load", "60"]),
    ("evaluate_synthetic_quality.py", [])
]

print(" Starting TimeGAN pipeline...\n")

for script, args in scripts:
    script_path = os.path.join(SCRIPT_DIR, script)
    print(f" Running {script} {' '.join(args)}...")
    try:
        subprocess.run(["python3", script_path] + args, check=True)
        print(f" Completed {script}\n")
    except subprocess.CalledProcessError:
        print(f" Failed while executing {script}")
        break

print(" Pipeline finished.")
