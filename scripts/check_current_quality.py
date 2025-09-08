# === check_current_quality.py (Check Current Model Quality) ===
import numpy as np
import pandas as pd
import os
import json
from tensorflow.keras.models import load_model
from joblib import load

def check_current_quality():
    """Check the quality of the current under-trained model"""
    
    print("="*60)
    print("CURRENT MODEL QUALITY CHECK (4 EPOCHS)")
    print("="*60)
    
    # Load configuration
    with open('config/timegan_config.json') as f:
        config = json.load(f)
    
    load_conditions = config['load_conditions']
    features = config['features']
    seq_len = config['sequence_length']
    noise_dim = config['noise_dim']
    
    print(f"[INFO] Load conditions: {load_conditions}")
    print(f"[INFO] Features: {features}")
    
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
        print(f"[ERROR] Missing files: {missing_files}")
        return False
    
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
        z = np.random.normal(size=(num_samples, seq_len, noise_dim))
        cond = np.full((num_samples, seq_len, 1), load_percent / 100.0)
        gen_input = np.concatenate([cond, z], axis=-1)
        
        h_fake = generator.predict(gen_input, verbose=0)
        h_fake_sup = supervisor.predict(h_fake, verbose=0)
        generated = recovery.predict(h_fake_sup, verbose=0)
        
        generated_real = generated[:, :, :len(features)]
        unscaled = scaler.inverse_transform(generated_real.reshape(-1, len(features)))
        
        return unscaled.reshape(num_samples, seq_len, len(features))
    
    # Test each load condition
    print(f"\n[INFO] Testing current model quality:")
    results = {}
    
    for load in load_conditions:
        print(f"\n[TEST] Load {load}%:")
        
        try:
            synthetic = generate_test_sequences(load, num_samples=100)
            
            # Calculate statistics
            cpu_means = np.mean(synthetic[:, :, 0], axis=1)
            actual_mean = np.mean(cpu_means)
            actual_std = np.std(cpu_means)
            alignment_error = abs(actual_mean - load)
            
            results[load] = {
                'mean_cpu': actual_mean,
                'std_cpu': actual_std,
                'alignment_error': alignment_error
            }
            
            print(f"  Target CPU: {load}%")
            print(f"  Generated CPU: {actual_mean:.2f}% ± {actual_std:.2f}%")
            print(f"  Alignment Error: {alignment_error:.2f}%")
            
            # Quality assessment
            if alignment_error < 10:
                quality = "✓ EXCELLENT"
            elif alignment_error < 20:
                quality = "✓ GOOD"
            elif alignment_error < 30:
                quality = "⚠ ACCEPTABLE"
            else:
                quality = "✗ POOR"
            
            print(f"  Quality: {quality}")
            
        except Exception as e:
            print(f"  [ERROR] Failed: {e}")
            results[load] = {'error': str(e)}
    
    # Overall assessment
    print(f"\n" + "="*60)
    print("OVERALL ASSESSMENT")
    print("="*60)
    
    if results:
        avg_error = np.mean([r['alignment_error'] for r in results.values() if 'error' not in r])
        max_error = np.max([r['alignment_error'] for r in results.values() if 'error' not in r])
        
        print(f"Average alignment error: {avg_error:.2f}%")
        print(f"Maximum alignment error: {max_error:.2f}%")
        
        if avg_error > 30:
            print("\n❌ CRITICAL: Model is severely under-trained!")
            print("   - 4 epochs is insufficient for conditional TimeGAN")
            print("   - Generated data will not match target loads")
            print("   - Need to retrain for at least 50-100 epochs")
            print("\n🎯 RECOMMENDATION: Run full training pipeline")
            print("   python main.py")
            
        elif avg_error > 20:
            print("\n⚠ WARNING: Model needs more training")
            print("   - Current quality is acceptable but not optimal")
            print("   - Consider training for more epochs")
            
        else:
            print("\n✅ GOOD: Model quality is acceptable")
    
    return results

if __name__ == "__main__":
    check_current_quality() 