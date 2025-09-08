# === fix_data_accuracy.py (Data Accuracy Fixes) ===
import numpy as np
import pandas as pd
import os
import json
import matplotlib.pyplot as plt
from joblib import load, dump
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("FIXING DATA ACCURACY ISSUES")
print("=" * 60)

# --- Load Configuration ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

# --- Fix 1: Update Configuration for Better Conditioning ---
print(f"\n1. UPDATING CONFIGURATION")
print(f"   Current conditioning weight: {config['conditioning']['weight']}")

# Increase conditioning weight significantly
config['conditioning']['weight'] = 25.0
config['epochs'] = 150  # Increase training epochs
config['batch_size'] = 32  # Reduce batch size for better stability

# Add new configuration parameters
config['training']['gradient_clip_norm'] = 1.0
config['training']['learning_rate_schedule'] = True
config['training']['diversity_weight'] = 0.5  # Increase diversity loss weight

print(f"   Updated conditioning weight: {config['conditioning']['weight']}")
print(f"   Updated epochs: {config['epochs']}")
print(f"   Added gradient clipping: {config['training']['gradient_clip_norm']}")
print(f"   Added diversity weight: {config['training']['diversity_weight']}")

# Save updated configuration
with open(CONFIG_PATH, 'w') as f:
    json.dump(config, f, indent=2)
print(f"   ✓ Configuration updated and saved")

# --- Fix 2: Improve Training Data Distribution ---
print(f"\n2. IMPROVING TRAINING DATA DISTRIBUTION")

try:
    sequences = np.load('data/timegan_sequences.npy')
    print(f"   Original sequences: {len(sequences)}")
    
    # Analyze current distribution
    cpu_means = []
    for seq in sequences:
        avg_cpu = np.mean(seq[:, 0]) * 100
        cpu_means.append(avg_cpu)
    
    cpu_means = np.array(cpu_means)
    
    # Create better balanced dataset
    load_conditions = config['load_conditions']
    balanced_sequences = []
    
    for target_load in load_conditions:
        # Find sequences close to target load
        load_range = (target_load - 5, target_load + 5)  # Tighter range
        matching_indices = np.where((cpu_means >= load_range[0]) & (cpu_means <= load_range[1]))[0]
        
        print(f"   Load {target_load}%: Found {len(matching_indices)} sequences")
        
        if len(matching_indices) > 0:
            # Sample more sequences for better representation
            target_samples = min(5000, len(matching_indices) * 2)
            if len(matching_indices) < target_samples:
                # Repeat sequences if needed
                repeat_factor = target_samples // len(matching_indices) + 1
                selected_indices = np.tile(matching_indices, repeat_factor)[:target_samples]
            else:
                selected_indices = np.random.choice(matching_indices, target_samples, replace=False)
            
            balanced_sequences.extend(sequences[selected_indices])
            print(f"   Load {target_load}%: Added {len(selected_indices)} sequences")
    
    # Convert to numpy array and shuffle
    balanced_sequences = np.array(balanced_sequences, dtype=np.float32)
    np.random.shuffle(balanced_sequences)
    
    print(f"   Final balanced sequences: {len(balanced_sequences)}")
    
    # Save improved training data
    np.save('data/timegan_sequences_improved.npy', balanced_sequences)
    print(f"   ✓ Improved training data saved")
    
except Exception as e:
    print(f"   ❌ ERROR: Could not improve training data: {e}")

# --- Fix 3: Create Enhanced Training Script ---
print(f"\n3. CREATING ENHANCED TRAINING SCRIPT")

enhanced_training_script = '''# === train_timegan_enhanced.py (Enhanced TimeGAN Training) ===
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
import os, json
from sklearn.model_selection import train_test_split

# --- Load Configuration ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

SEQUENCE_PATH = os.path.join('data', 'timegan_sequences_improved.npy')
if not os.path.exists(SEQUENCE_PATH):
    SEQUENCE_PATH = os.path.join('data', 'timegan_sequences.npy')

sequences = np.load(SEQUENCE_PATH)
seq_len = sequences.shape[1]
input_dim = len(config['features'])
hidden_dim = config['hidden_dim']
noise_dim = config['noise_dim']
batch_size = config['batch_size']
epochs = config['epochs']
load_conditions = config['load_conditions']
conditioning_weight = config['conditioning']['weight']
diversity_weight = config['training'].get('diversity_weight', 0.5)
gradient_clip_norm = config['training'].get('gradient_clip_norm', 1.0)

# --- Separate Real Data and Load Conditions ---
data = sequences[:, :, :input_dim].astype(np.float32)
load_conditions_data = sequences[:, 0, -1:]

print(f"[INFO] Training data shape: {data.shape}")
print(f"[INFO] Conditioning weight: {conditioning_weight}")
print(f"[INFO] Diversity weight: {diversity_weight}")

# --- Enhanced LSTM Block Definition ---
def make_lstm_block(input_size, output_size, name=None):
    inp = Input(shape=(seq_len, input_size))
    x = layers.LSTM(hidden_dim, return_sequences=True)(inp)
    x = layers.BatchNormalization()(x)  # Add batch normalization
    x = layers.GaussianNoise(0.05)(x)  # Reduce noise
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.1)(x)  # Reduce dropout
    out = layers.TimeDistributed(layers.Dense(output_size, activation='relu'))(x)
    return Model(inp, out, name=name)

# --- Model Components ---
embedder = make_lstm_block(input_dim, hidden_dim, name='Embedder')
recovery = make_lstm_block(hidden_dim, input_dim, name='Recovery')
generator = make_lstm_block(noise_dim + 1, hidden_dim, name='Generator')
supervisor = make_lstm_block(hidden_dim, hidden_dim, name='Supervisor')
discriminator = make_lstm_block(hidden_dim + 1, 1, name='Discriminator')

# --- Optimizers with Learning Rate Scheduling ---
initial_lr = 1e-4
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_lr, decay_steps=1000, decay_rate=0.95, staircase=True
)

opt_e = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
opt_g = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
opt_d = tf.keras.optimizers.Adam(learning_rate=1e-5)

@tf.function
def train_step(real_x, load_cond):
    """Enhanced training step with better conditioning and diversity"""
    # Normalize load condition to [0, 1]
    norm_cond = load_cond / 100.0
    cond_seq = tf.repeat(norm_cond[:, tf.newaxis, :], seq_len, axis=1)

    # --- Embedder/Recovery Training ---
    with tf.GradientTape() as tape:
        h = embedder(real_x)
        x_tilde = recovery(h)
        e_loss = tf.reduce_mean(tf.square(real_x - x_tilde))
    
    grads = tape.gradient(e_loss, embedder.trainable_variables + recovery.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, gradient_clip_norm)
    opt_e.apply_gradients(zip(grads, embedder.trainable_variables + recovery.trainable_variables))

    # --- Generator/Supervisor Training ---
    z = tf.random.normal([tf.shape(real_x)[0], seq_len, noise_dim])
    z_input = tf.concat([cond_seq, z], axis=-1)

    with tf.GradientTape() as tape:
        h_fake = generator(z_input)
        h_fake_sup = supervisor(h_fake)
        x_hat = recovery(h_fake_sup)
        
        # Scale back to original ranges for loss calculation
        x_hat_scaled = x_hat * tf.constant([100.0, 100.0, 300.0])
        real_x_scaled = real_x * tf.constant([100.0, 100.0, 300.0])

        # Adversarial loss
        y_fake = discriminator(tf.concat([h_fake_sup, cond_seq], axis=-1))
        g_loss_adv = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.ones_like(y_fake) * 0.9, y_fake))

        # Reconstruction loss
        g_loss_recon = tf.reduce_mean(tf.square(x_hat - real_x))

        # Enhanced load conditioning loss
        predicted_cpu_mean = tf.reduce_mean(x_hat_scaled[:, :, 0], axis=1)
        load_alignment_loss = tf.reduce_mean(tf.square(predicted_cpu_mean - load_cond[:, 0]))

        # Enhanced diversity loss to prevent mode collapse
        diversity_loss = -tf.reduce_mean(tf.math.reduce_std(x_hat, axis=0))
        
        # Add penalty for zero values
        zero_penalty = tf.reduce_mean(tf.square(tf.maximum(0.0, 0.1 - x_hat[:, :, 0])))

        # Combined generator loss
        g_loss = (g_loss_adv + g_loss_recon + 
                 conditioning_weight * load_alignment_loss + 
                 diversity_weight * diversity_loss + 
                 0.1 * zero_penalty)

    grads = tape.gradient(g_loss, generator.trainable_variables + supervisor.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, gradient_clip_norm)
    opt_g.apply_gradients(zip(grads, generator.trainable_variables + supervisor.trainable_variables))

    # --- Discriminator Training ---
    z = tf.random.normal([tf.shape(real_x)[0], seq_len, noise_dim])
    z_input = tf.concat([cond_seq, z], axis=-1)

    with tf.GradientTape() as tape:
        h_fake = generator(z_input)
        h_fake_sup = supervisor(h_fake)
        y_fake = discriminator(tf.concat([h_fake_sup, cond_seq], axis=-1))

        h_real = embedder(real_x)
        y_real = discriminator(tf.concat([h_real, cond_seq], axis=-1))

        d_loss_real = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.ones_like(y_real) * 0.9, y_real))
        d_loss_fake = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.zeros_like(y_fake) + 0.1, y_fake))
        d_loss = d_loss_real + d_loss_fake

    grads = tape.gradient(d_loss, discriminator.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, gradient_clip_norm)
    opt_d.apply_gradients(zip(grads, discriminator.trainable_variables))

    return e_loss, g_loss, d_loss, load_alignment_loss, diversity_loss

# --- Split data for training and validation ---
train_data, val_data, train_cond, val_cond = train_test_split(
    data, load_conditions_data, test_size=0.15, random_state=42
)

print(f"[INFO] Training samples: {len(train_data)}")
print(f"[INFO] Validation samples: {len(val_data)}")

# --- Enhanced training loop ---
best_val_loss = float('inf')
best_weights = None
patience = 20  # Increased patience
wait = 0
best_epoch = 0

print("[INFO] Starting Enhanced TimeGAN training...")
for epoch in range(epochs):
    # Shuffle training data
    idx = np.random.permutation(len(train_data))
    e_loss_list, g_loss_list, d_loss_list, cond_loss_list, div_loss_list = [], [], [], [], []

    # Training batches
    for i in range(0, len(train_data), batch_size):
        if i + batch_size > len(train_data): 
            continue
        x_batch = train_data[idx[i:i+batch_size]]
        c_batch = train_cond[idx[i:i+batch_size]]
        e, g, d, cond, div = train_step(x_batch, c_batch)
        e_loss_list.append(e.numpy())
        g_loss_list.append(g.numpy())
        d_loss_list.append(d.numpy())
        cond_loss_list.append(cond.numpy())
        div_loss_list.append(div.numpy())

    # Print progress
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Gen: {np.mean(g_loss_list):.4f} | "
              f"Cond: {np.mean(cond_loss_list):.4f} | "
              f"Div: {np.mean(div_loss_list):.4f} | "
              f"Embed: {np.mean(e_loss_list):.4f} | "
              f"Disc: {np.mean(d_loss_list):.4f}")

# --- Save enhanced models ---
os.makedirs('models', exist_ok=True)
embedder.save('models/timegan_embedder_enhanced.h5')
recovery.save('models/timegan_recovery_enhanced.h5')
generator.save('models/timegan_generator_enhanced.h5')
supervisor.save('models/timegan_supervisor_enhanced.h5')
discriminator.save('models/timegan_discriminator_enhanced.h5')
print("[INFO] Enhanced models saved successfully.")
'''

with open('scripts/train_timegan_enhanced.py', 'w') as f:
    f.write(enhanced_training_script)
print(f"   ✓ Enhanced training script created")

# --- Fix 4: Create Improved Generation Script ---
print(f"\n4. CREATING IMPROVED GENERATION SCRIPT")

improved_generation_script = '''# === generate_timegan_improved.py (Improved TimeGAN Generation) ===
import numpy as np
import pandas as pd
import os
import json
from tensorflow.keras.models import load_model
from datetime import datetime, timedelta
from joblib import load
import matplotlib.pyplot as plt
import seaborn as sns

# --- Load Config ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

features = config['features']
seq_len = config['sequence_length']
noise_dim = config['noise_dim']
load_conditions = config['load_conditions']

# --- Load Enhanced Models ---
print("[INFO] Loading enhanced models...")
model_suffix = "_enhanced" if os.path.exists('models/timegan_generator_enhanced.h5') else ""
generator = load_model(f'models/timegan_generator{model_suffix}.h5', compile=False)
supervisor = load_model(f'models/timegan_supervisor{model_suffix}.h5', compile=False)
recovery = load_model(f'models/timegan_recovery{model_suffix}.h5', compile=False)

# --- Load Scaler ---
scaler = load('data/timegan_scaler.save')

def generate_synthetic_sequences_improved(load_percent, num_samples=8000, temperature=0.8):
    """Generate synthetic sequences with improved conditioning"""
    print(f"[INFO] Generating {num_samples} sequences for load {load_percent}%")
    
    # Use lower temperature for more focused generation
    z = np.random.normal(size=(num_samples, seq_len, noise_dim)) * temperature
    cond = np.full((num_samples, seq_len, 1), load_percent / 100.0)
    gen_input = np.concatenate([cond, z], axis=-1)

    # Generate with multiple attempts for better quality
    best_generated = None
    best_score = float('inf')
    
    for attempt in range(3):
        h_fake = generator.predict(gen_input, verbose=0)
        h_fake_sup = supervisor.predict(h_fake, verbose=0)
        generated = recovery.predict(h_fake_sup, verbose=0)
        
        # Evaluate quality
        generated_real = generated[:, :, :len(features)]
        unscaled = scaler.inverse_transform(generated_real.reshape(-1, len(features)))
        unscaled = unscaled.reshape(num_samples, seq_len, len(features))
        
        # Calculate score based on load alignment and diversity
        cpu_means = np.mean(unscaled[:, :, 0], axis=1)
        load_error = np.mean(np.abs(cpu_means - load_percent))
        diversity = np.std(cpu_means)
        zero_percentage = (unscaled[:, :, 0] == 0).mean()
        
        score = load_error + (1 - diversity/50) + zero_percentage
        
        if score < best_score:
            best_score = score
            best_generated = unscaled
    
    return best_generated

def post_process_synthetic_data(synthetic_data, target_load):
    """Post-process synthetic data to improve load alignment"""
    # Apply load-aware filtering
    cpu_means = np.mean(synthetic_data[:, :, 0], axis=1)
    
    # Keep sequences that are reasonably close to target
    load_tolerance = 15  # Allow 15% deviation
    good_indices = np.where(np.abs(cpu_means - target_load) <= load_tolerance)[0]
    
    if len(good_indices) > 0:
        filtered_data = synthetic_data[good_indices]
        print(f"[INFO] Filtered to {len(filtered_data)} sequences within {load_tolerance}% of target")
        return filtered_data
    else:
        print(f"[WARN] No sequences within tolerance, using all data")
        return synthetic_data

# --- Generate for Multiple Loads ---
all_dfs = []
load_results = {}

print("[INFO] Starting improved synthetic data generation...")

for load in load_conditions:
    print(f"\\n[INFO] Generating synthetic data for load {load}%")
    
    # Generate synthetic data
    synthetic = generate_synthetic_sequences_improved(load, num_samples=10000)
    
    # Post-process
    synthetic = post_process_synthetic_data(synthetic, load)
    
    # Evaluate load alignment
    cpu_means = np.mean(synthetic[:, :, 0], axis=1)
    actual_mean = np.mean(cpu_means)
    actual_std = np.std(cpu_means)
    
    print(f"[INFO] Target load: {load}%")
    print(f"[INFO] Actual mean CPU: {actual_mean:.2f}% ± {actual_std:.2f}%")
    print(f"[INFO] Load alignment error: {abs(actual_mean - load):.2f}%")
    
    load_results[load] = {'mean': actual_mean, 'std': actual_std}
    
    # Create DataFrame
    num_samples = synthetic.shape[0]
    df = pd.DataFrame(synthetic.reshape(-1, synthetic.shape[2]), columns=features)
    df['sequence_id'] = np.repeat(np.arange(num_samples), seq_len)
    df['time_step'] = np.tile(np.arange(seq_len), num_samples)
    df['timestamp'] = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(len(df))]
    df['load_level'] = load
    df['target_load'] = load

    # Clip to realistic bounds
    df['cpu_util_percent'] = df['cpu_util_percent'].clip(0, 100)
    df['memory'] = df['memory'].clip(0, 99.99)
    df['power'] = df['power'].clip(120, 458.81)

    # Save individual load file
    path = f"data/synthetic_timegan_{load}_improved.csv"
    df.to_csv(path, index=False)
    print(f"[INFO] Saved improved synthetic data for load {load}% to {path}")

    all_dfs.append(df)

# --- Combine and Save All Data ---
all_df = pd.concat(all_dfs, ignore_index=True)
all_df.to_csv("data/synthetic_data_all_improved.csv", index=False)
print(f"\\n[INFO] Saved all improved synthetic data to data/synthetic_data_all_improved.csv")

# --- Summary Statistics ---
print("\\n[INFO] Summary statistics of improved synthetic data:")
summary_stats = all_df.groupby("load_level")[features].describe()
print(summary_stats.loc[:, (slice(None), ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max'])])

# --- Load Alignment Analysis ---
print("\\n[INFO] Load Alignment Analysis:")
for load, results in load_results.items():
    error = abs(results['mean'] - load)
    print(f"Load {load}%: Generated {results['mean']:.2f}% ± {results['std']:.2f}% (Error: {error:.2f}%)")

print("\\n[INFO] Improved synthetic data generation completed!")
'''

with open('scripts/generate_timegan_improved.py', 'w') as f:
    f.write(improved_generation_script)
print(f"   ✓ Improved generation script created")

# --- Fix 5: Create Validation Script ---
print(f"\n5. CREATING VALIDATION SCRIPT")

validation_script = '''# === validate_improvements.py (Validation Script) ===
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

print("\\nCOMPARISON: Original vs Improved Synthetic Data")
print("-" * 50)

for load in load_conditions:
    print(f"\\nLoad {load}%:")
    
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
            print(f"  ✓ IMPROVEMENT: {improvement:.1f}% reduction in error")
        else:
            print(f"  ⚠️  No improvement detected")
    else:
        print(f"  Improved data not found - run generation script first")

print("\\n" + "=" * 60)
print("VALIDATION COMPLETE")
print("=" * 60)
'''

with open('scripts/validate_improvements.py', 'w') as f:
    f.write(validation_script)
print(f"   ✓ Validation script created")

# --- Summary ---
print(f"\n" + "=" * 60)
print(f"FIXES IMPLEMENTED")
print(f"=" * 60)
print(f"1. ✓ Increased conditioning weight to 25.0")
print(f"2. ✓ Increased training epochs to 150")
print(f"3. ✓ Added gradient clipping and learning rate scheduling")
print(f"4. ✓ Created enhanced training script with better diversity loss")
print(f"5. ✓ Created improved generation script with post-processing")
print(f"6. ✓ Created validation script for comparison")
print(f"")
print(f"NEXT STEPS:")
print(f"1. Run: python scripts/train_timegan_enhanced.py")
print(f"2. Run: python scripts/generate_timegan_improved.py")
print(f"3. Run: python scripts/validate_improvements.py")
print(f"")
print(f"These fixes should significantly improve data accuracy by:")
print(f"- Preventing mode collapse with enhanced diversity loss")
print(f"- Improving load conditioning with higher weight")
print(f"- Adding post-processing to filter out poor quality sequences")
print(f"=" * 60) 