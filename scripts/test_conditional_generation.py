# === test_conditional_generation.py (Test Conditional Generation) ===
import numpy as np
import pandas as pd
import os
import json
from tensorflow.keras.models import load_model
from joblib import load
import matplotlib.pyplot as plt

def test_conditional_generation():
    """Test the conditional generation functionality"""
    
    print("[TEST] Testing Multi-Conditional TimeGAN Generation")
    print("="*60)
    
    # Load configuration
    config_path = os.path.join('config', 'timegan_config.json')
    with open(config_path) as f:
        config = json.load(f)
    
    features = config['features']
    seq_len = config['sequence_length']
    noise_dim = config['noise_dim']
    load_conditions = config['load_conditions']
    
    print(f"[INFO] Features: {features}")
    print(f"[INFO] Sequence length: {seq_len}")
    print(f"[INFO] Load conditions: {load_conditions}")
    
    # Check if models exist
    model_files = [
        'models/timegan_generator_best.h5',
        'models/timegan_supervisor.h5',
        'models/timegan_recovery.h5',
        'data/timegan_scaler.save'
    ]
    
    missing_files = []
    for file_path in model_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print(f"[ERROR] Missing required files: {missing_files}")
        print("[ERROR] Please run the training pipeline first: python main.py")
        return False
    
    print("[INFO] All required files found")
    
    # Load models
    try:
        generator = load_model('models/timegan_generator_best.h5', compile=False)
        supervisor = load_model('models/timegan_supervisor.h5', compile=False)
        recovery = load_model('models/timegan_recovery.h5', compile=False)
        scaler = load('data/timegan_scaler.save')
        print("[INFO] Models loaded successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load models: {e}")
        return False
    
    # Test generation function
    def generate_test_sequences(load_percent, num_samples=100):
        """Generate test sequences for a specific load"""
        z = np.random.normal(size=(num_samples, seq_len, noise_dim))
        cond = np.full((num_samples, seq_len, 1), load_percent / 100.0)
        gen_input = np.concatenate([cond, z], axis=-1)
        
        h_fake = generator.predict(gen_input, verbose=0)
        h_fake_sup = supervisor.predict(h_fake, verbose=0)
        generated = recovery.predict(h_fake_sup, verbose=0)
        
        generated_real = generated[:, :, :len(features)]
        unscaled = scaler.inverse_transform(generated_real.reshape(-1, len(features)))
        
        return unscaled.reshape(num_samples, seq_len, len(features))
    
    # Test generation for each load condition
    test_results = {}
    
    for load in load_conditions:
        print(f"\n[TEST] Testing generation for load {load}%")
        
        try:
            # Generate test sequences
            synthetic = generate_test_sequences(load, num_samples=100)
            
            # Calculate statistics
            cpu_means = np.mean(synthetic[:, :, 0], axis=1)
            actual_mean = np.mean(cpu_means)
            actual_std = np.std(cpu_means)
            alignment_error = abs(actual_mean - load)
            
            test_results[load] = {
                'mean_cpu': actual_mean,
                'std_cpu': actual_std,
                'alignment_error': alignment_error,
                'shape': synthetic.shape
            }
            
            print(f"  Generated shape: {synthetic.shape}")
            print(f"  Mean CPU: {actual_mean:.2f}% ± {actual_std:.2f}%")
            print(f"  Target: {load}%")
            print(f"  Alignment error: {alignment_error:.2f}%")
            
            # Check bounds
            cpu_data = synthetic[:, :, 0].flatten()
            mem_data = synthetic[:, :, 1].flatten()
            power_data = synthetic[:, :, 2].flatten()
            
            print(f"  CPU range: [{cpu_data.min():.2f}, {cpu_data.max():.2f}]")
            print(f"  Memory range: [{mem_data.min():.2f}, {mem_data.max():.2f}]")
            print(f"  Power range: [{power_data.min():.2f}, {power_data.max():.2f}]")
            
        except Exception as e:
            print(f"  [ERROR] Failed to generate for load {load}%: {e}")
            test_results[load] = {'error': str(e)}
    
    # Create test visualization
    try:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, load in enumerate(load_conditions):
            if 'error' not in test_results[load]:
                synthetic = generate_test_sequences(load, num_samples=100)
                cpu_data = synthetic[:, :, 0].flatten()
                
                axes[i].hist(cpu_data, bins=30, alpha=0.7, label=f'Generated')
                axes[i].axvline(load, color='red', linestyle='--', linewidth=2, label=f'Target: {load}%')
                axes[i].set_xlabel('CPU Utilization (%)')
                axes[i].set_ylabel('Frequency')
                axes[i].set_title(f'Load {load}% - Test Generation')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("data/test_generation_results.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("\n[INFO] Test visualization saved to data/test_generation_results.png")
        
    except Exception as e:
        print(f"[WARN] Failed to create visualization: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    success_count = 0
    total_alignment_error = 0
    
    for load, results in test_results.items():
        if 'error' not in results:
            success_count += 1
            total_alignment_error += results['alignment_error']
            print(f"Load {load}%: ✓ Success (Error: {results['alignment_error']:.2f}%)")
        else:
            print(f"Load {load}%: ✗ Failed ({results['error']})")
    
    print(f"\nOverall Results:")
    print(f"  Successful generations: {success_count}/{len(load_conditions)}")
    if success_count > 0:
        avg_error = total_alignment_error / success_count
        print(f"  Average alignment error: {avg_error:.2f}%")
        
        if avg_error < 10:
            print(f"  Status: ✓ GOOD (Low alignment error)")
        elif avg_error < 20:
            print(f"  Status: ⚠ ACCEPTABLE (Moderate alignment error)")
        else:
            print(f"  Status: ✗ POOR (High alignment error)")
    else:
        print(f"  Status: ✗ FAILED (No successful generations)")
    
    return success_count == len(load_conditions)

if __name__ == "__main__":
    success = test_conditional_generation()
    if success:
        print("\n[SUCCESS] All tests passed! Conditional generation is working correctly.")
    else:
        print("\n[FAILURE] Some tests failed. Please check the implementation.") 