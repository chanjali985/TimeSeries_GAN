# === refine_and_train_gan.py (Complete GAN Pipeline) ===
import numpy as np
import pandas as pd
import os
import json
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from joblib import dump, load
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("COMPLETE TIMEGAN PIPELINE: RAW DATA REFINEMENT + MODEL TRAINING")
print("=" * 70)

# --- Step 1: Analyze and Refine Raw Data ---
print(f"\n1. ANALYZING AND REFINING RAW DATA")
print(f"=" * 50)

def analyze_raw_data():
    """Analyze raw data quality and identify issues"""
    print(f"Loading raw data...")
    
    raw_df = pd.read_csv('data/raw_data.csv')
    print(f"Raw data shape: {raw_df.shape}")
    
    # Check data quality
    print(f"\nData Quality Analysis:")
    print(f"  CPU range: [{raw_df['cpu_util_percent'].min():.2f}, {raw_df['cpu_util_percent'].max():.2f}]")
    print(f"  Memory range: [{raw_df['memory'].min():.2f}, {raw_df['memory'].max():.2f}]")
    print(f"  Power range: [{raw_df['power'].min():.2f}, {raw_df['power'].max():.2f}]")
    
    # Check for invalid values
    invalid_cpu = ((raw_df['cpu_util_percent'] < 0) | (raw_df['cpu_util_percent'] > 100)).sum()
    invalid_memory = ((raw_df['memory'] < 0) | (raw_df['memory'] > 100)).sum()
    invalid_power = (raw_df['power'] < 0).sum()
    
    print(f"  Invalid CPU values: {invalid_cpu}")
    print(f"  Invalid memory values: {invalid_memory}")
    print(f"  Invalid power values: {invalid_power}")
    
    # Check for missing values
    missing_cpu = raw_df['cpu_util_percent'].isna().sum()
    missing_memory = raw_df['memory'].isna().sum()
    missing_power = raw_df['power'].isna().sum()
    
    print(f"  Missing CPU values: {missing_cpu}")
    print(f"  Missing memory values: {missing_memory}")
    print(f"  Missing power values: {missing_power}")
    
    return raw_df

def refine_raw_data(raw_df):
    """Refine raw data for better GAN training"""
    print(f"\nRefining raw data...")
    
    refined_df = raw_df.copy()
    
    # 1. Remove invalid values
    pre_clean = len(refined_df)
    refined_df = refined_df[
        (refined_df['cpu_util_percent'].between(0, 100)) &
        (refined_df['memory'].between(0, 100)) &
        (refined_df['power'].between(0, 500))  # Allow higher power values
    ]
    print(f"  Removed {pre_clean - len(refined_df)} invalid rows")
    
    # 2. Handle missing values
    refined_df = refined_df.dropna(subset=['cpu_util_percent', 'memory', 'power'])
    print(f"  Removed {pre_clean - len(refined_df)} rows with missing values")
    
    # 3. Add load-aware features
    print(f"  Adding load-aware features...")
    
    # Create load bins for better conditioning
    refined_df['load_bin'] = pd.cut(refined_df['cpu_util_percent'], 
                                   bins=[0, 30, 60, 100], 
                                   labels=['low', 'medium', 'high'])
    
    # Add time-based features
    refined_df['timestamp'] = pd.to_datetime(refined_df['timestamp'])
    refined_df['hour'] = refined_df['timestamp'].dt.hour
    refined_df['day_of_week'] = refined_df['timestamp'].dt.dayofweek
    
    # 4. Create balanced load distribution
    print(f"  Creating balanced load distribution...")
    
    # Target load conditions
    target_loads = [30, 60, 90]
    balanced_data = []
    
    for target_load in target_loads:
        # Find data close to target load
        load_range = (target_load - 10, target_load + 10)
        matching_data = refined_df[
            (refined_df['cpu_util_percent'] >= load_range[0]) & 
            (refined_df['cpu_util_percent'] <= load_range[1])
        ]
        
        print(f"    Load {target_load}%: Found {len(matching_data)} samples")
        
        if len(matching_data) > 0:
            # Sample more data for this load level
            target_samples = min(5000, len(matching_data) * 2)
            if len(matching_data) < target_samples:
                # Repeat data if needed
                repeat_factor = target_samples // len(matching_data) + 1
                sampled_data = pd.concat([matching_data] * repeat_factor, ignore_index=True)
                sampled_data = sampled_data.head(target_samples)
            else:
                sampled_data = matching_data.sample(n=target_samples, random_state=42)
            
            # Add target load label
            sampled_data['target_load'] = target_load
            balanced_data.append(sampled_data)
    
    # Combine balanced data
    refined_df = pd.concat(balanced_data, ignore_index=True)
    print(f"  Final refined data shape: {refined_df.shape}")
    
    return refined_df

def create_sequences_for_gan(refined_df):
    """Create sequences optimized for GAN training"""
    print(f"\nCreating sequences for GAN training...")
    
    # Load configuration
    with open('config/timegan_config.json') as f:
        config = json.load(f)
    
    sequence_length = config['sequence_length']
    features = config['features']
    
    sequences = []
    load_conditions = []
    
    # Group by machine_id and target_load
    for (machine_id, target_load), group in refined_df.groupby(['machine_id', 'target_load']):
        group = group.sort_values('timestamp')
        
        if len(group) < sequence_length:
            continue
        
        # Create overlapping sequences
        for i in range(len(group) - sequence_length + 1):
            seq_data = group.iloc[i:i+sequence_length][features].values
            
            # Normalize sequence
            seq_normalized = seq_data / np.array([100.0, 100.0, 300.0])  # Normalize to [0,1]
            
            # Add load condition as additional feature
            load_condition = np.full((sequence_length, 1), target_load / 100.0)
            seq_with_load = np.concatenate([seq_normalized, load_condition], axis=1)
            
            sequences.append(seq_with_load)
            load_conditions.append(target_load)
    
    sequences = np.array(sequences, dtype=np.float32)
    print(f"  Created {len(sequences)} sequences")
    print(f"  Sequence shape: {sequences.shape}")
    
    # Shuffle sequences
    indices = np.random.permutation(len(sequences))
    sequences = sequences[indices]
    
    return sequences

# --- Step 2: Enhanced GAN Training ---
print(f"\n2. ENHANCED GAN TRAINING")
print(f"=" * 50)

def create_enhanced_gan_script():
    """Create enhanced GAN training script"""
    
    gan_script = '''# === train_enhanced_gan.py ===
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
import os, json
from sklearn.model_selection import train_test_split

print("=" * 60)
print("ENHANCED TIMEGAN TRAINING")
print("=" * 60)

# Load configuration
with open('config/timegan_config.json') as f:
    config = json.load(f)

# Load refined sequences
sequences = np.load('data/refined_sequences.npy')
print(f"Loaded {len(sequences)} refined sequences")

seq_len = sequences.shape[1]
input_dim = len(config['features'])
hidden_dim = config['hidden_dim']
noise_dim = config['noise_dim']
batch_size = config['batch_size']
epochs = config['epochs']
conditioning_weight = config['conditioning']['weight']

# Separate data and load conditions
data = sequences[:, :, :input_dim].astype(np.float32)
load_conditions_data = sequences[:, 0, -1:]

print(f"Data shape: {data.shape}")
print(f"Conditioning weight: {conditioning_weight}")

# Enhanced LSTM block with better architecture
def make_enhanced_lstm_block(input_size, output_size, name=None):
    inp = Input(shape=(seq_len, input_size))
    
    # First LSTM layer
    x = layers.LSTM(hidden_dim, return_sequences=True, dropout=0.1)(inp)
    x = layers.BatchNormalization()(x)
    
    # Second LSTM layer for deeper representation
    x = layers.LSTM(hidden_dim // 2, return_sequences=True, dropout=0.1)(x)
    x = layers.BatchNormalization()(x)
    
    # Add residual connection
    if input_size == hidden_dim // 2:
        x = layers.Add()([x, inp])
    
    # Output layer
    out = layers.TimeDistributed(layers.Dense(output_size, activation='relu'))(x)
    return Model(inp, out, name=name)

# Create enhanced model components
embedder = make_enhanced_lstm_block(input_dim, hidden_dim, name='Embedder')
recovery = make_enhanced_lstm_block(hidden_dim, input_dim, name='Recovery')
generator = make_enhanced_lstm_block(noise_dim + 1, hidden_dim, name='Generator')
supervisor = make_enhanced_lstm_block(hidden_dim, hidden_dim, name='Supervisor')
discriminator = make_enhanced_lstm_block(hidden_dim + 1, 1, name='Discriminator')

# Enhanced optimizers with learning rate scheduling
initial_lr = 1e-4
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_lr, decay_steps=500, decay_rate=0.95, staircase=True
)

opt_e = tf.keras.optimizers.Adam(learning_rate=lr_schedule, beta_1=0.9, beta_2=0.999)
opt_g = tf.keras.optimizers.Adam(learning_rate=lr_schedule, beta_1=0.9, beta_2=0.999)
opt_d = tf.keras.optimizers.Adam(learning_rate=1e-5, beta_1=0.9, beta_2=0.999)

@tf.function
def enhanced_train_step(real_x, load_cond):
    """Enhanced training step with better conditioning and stability"""
    # Normalize load condition
    norm_cond = load_cond / 100.0
    cond_seq = tf.repeat(norm_cond[:, tf.newaxis, :], seq_len, axis=1)

    # Embedder/Recovery training
    with tf.GradientTape() as tape:
        h = embedder(real_x)
        x_tilde = recovery(h)
        e_loss = tf.reduce_mean(tf.square(real_x - x_tilde))
    
    grads = tape.gradient(e_loss, embedder.trainable_variables + recovery.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, 1.0)  # Gradient clipping
    opt_e.apply_gradients(zip(grads, embedder.trainable_variables + recovery.trainable_variables))

    # Generator/Supervisor training
    z = tf.random.normal([tf.shape(real_x)[0], seq_len, noise_dim])
    z_input = tf.concat([cond_seq, z], axis=-1)

    with tf.GradientTape() as tape:
        h_fake = generator(z_input)
        h_fake_sup = supervisor(h_fake)
        x_hat = recovery(h_fake_sup)
        
        # Scale for loss calculation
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

        # Diversity loss to prevent mode collapse
        diversity_loss = -tf.reduce_mean(tf.math.reduce_std(x_hat, axis=0))
        
        # Zero penalty to prevent mode collapse
        zero_penalty = tf.reduce_mean(tf.square(tf.maximum(0.0, 0.05 - x_hat[:, :, 0])))

        # Combined loss
        g_loss = (g_loss_adv + g_loss_recon + 
                 conditioning_weight * load_alignment_loss + 
                 0.3 * diversity_loss + 
                 0.1 * zero_penalty)

    grads = tape.gradient(g_loss, generator.trainable_variables + supervisor.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, 1.0)
    opt_g.apply_gradients(zip(grads, generator.trainable_variables + supervisor.trainable_variables))

    # Discriminator training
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
    grads, _ = tf.clip_by_global_norm(grads, 1.0)
    opt_d.apply_gradients(zip(grads, discriminator.trainable_variables))

    return e_loss, g_loss, d_loss, load_alignment_loss, diversity_loss

# Split data
train_data, val_data, train_cond, val_cond = train_test_split(
    data, load_conditions_data, test_size=0.15, random_state=42
)

print(f"Training samples: {len(train_data)}")
print(f"Validation samples: {len(val_data)}")

# Training loop
best_val_loss = float('inf')
best_weights = None
patience = 25
wait = 0
best_epoch = 0

print("\\nStarting enhanced training...")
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
        e, g, d, cond, div = enhanced_train_step(x_batch, c_batch)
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

# Save enhanced models
os.makedirs('models', exist_ok=True)
embedder.save('models/timegan_embedder_enhanced.h5')
recovery.save('models/timegan_recovery_enhanced.h5')
generator.save('models/timegan_generator_enhanced.h5')
supervisor.save('models/timegan_supervisor_enhanced.h5')
discriminator.save('models/timegan_discriminator_enhanced.h5')
print("\\nEnhanced models saved successfully!")
'''
    
    with open('scripts/train_enhanced_gan.py', 'w') as f:
        f.write(gan_script)
    print(f"  Enhanced GAN training script created")

def create_enhanced_generation_script():
    """Create enhanced generation script"""
    
    gen_script = '''# === generate_enhanced_gan.py ===
import numpy as np
import pandas as pd
import os
import json
from tensorflow.keras.models import load_model
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

print("=" * 60)
print("ENHANCED GAN GENERATION")
print("=" * 60)

# Load configuration
with open('config/timegan_config.json') as f:
    config = json.load(f)

features = config['features']
seq_len = config['sequence_length']
noise_dim = config['noise_dim']
load_conditions = config['load_conditions']

# Load enhanced models
print("Loading enhanced models...")
generator = load_model('models/timegan_generator_enhanced.h5', compile=False)
supervisor = load_model('models/timegan_supervisor_enhanced.h5', compile=False)
recovery = load_model('models/timegan_recovery_enhanced.h5', compile=False)

def generate_enhanced_sequences(load_percent, num_samples=8000):
    """Generate sequences with enhanced conditioning"""
    print(f"Generating {num_samples} sequences for load {load_percent}%")
    
    # Prepare input
    z = np.random.normal(size=(num_samples, seq_len, noise_dim))
    cond = np.full((num_samples, seq_len, 1), load_percent / 100.0)
    gen_input = np.concatenate([cond, z], axis=-1)

    # Generate
    h_fake = generator.predict(gen_input, verbose=0)
    h_fake_sup = supervisor.predict(h_fake, verbose=0)
    generated = recovery.predict(h_fake_sup, verbose=0)

    # Denormalize
    generated_real = generated[:, :, :len(features)]
    denormalized = generated_real * np.array([100.0, 100.0, 300.0])

    return denormalized

# Generate for all loads
all_dfs = []
load_results = {}

print("\\nGenerating enhanced synthetic data...")

for load in load_conditions:
    print(f"\\nProcessing load {load}%")
    
    # Generate data
    synthetic = generate_enhanced_sequences(load, num_samples=8000)
    
    # Evaluate quality
    cpu_means = np.mean(synthetic[:, :, 0], axis=1)
    actual_mean = np.mean(cpu_means)
    actual_std = np.std(cpu_means)
    
    print(f"  Generated CPU: {actual_mean:.2f}% ± {actual_std:.2f}% (Target: {load}%)")
    print(f"  Load alignment error: {abs(actual_mean - load):.2f}%")
    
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

    # Save
    path = f"data/synthetic_gan_{load}.csv"
    df.to_csv(path, index=False)
    print(f"  Saved to {path}")

    all_dfs.append(df)

# Combine and save
all_df = pd.concat(all_dfs, ignore_index=True)
all_df.to_csv("data/synthetic_data_gan_all.csv", index=False)
print(f"\\nCombined data saved: data/synthetic_data_gan_all.csv")

# Summary
print("\\nFinal Results:")
for load, results in load_results.items():
    error = abs(results['mean'] - load)
    print(f"Load {load}%: {results['mean']:.2f}% ± {results['std']:.2f}% (Error: {error:.2f}%)")

print("\\nEnhanced GAN generation completed!")
'''
    
    with open('scripts/generate_enhanced_gan.py', 'w') as f:
        f.write(gen_script)
    print(f"  Enhanced generation script created")

# --- Main Execution ---
if __name__ == "__main__":
    # Step 1: Analyze and refine raw data
    raw_df = analyze_raw_data()
    refined_df = refine_raw_data(raw_df)
    
    # Save refined data
    refined_df.to_csv('data/refined_raw_data.csv', index=False)
    print(f"  Refined raw data saved: data/refined_raw_data.csv")
    
    # Create sequences
    sequences = create_sequences_for_gan(refined_df)
    np.save('data/refined_sequences.npy', sequences)
    print(f"  Refined sequences saved: data/refined_sequences.npy")
    
    # Step 2: Create enhanced training scripts
    create_enhanced_gan_script()
    create_enhanced_generation_script()
    
    print(f"\n" + "=" * 70)
    print(f"PIPELINE SETUP COMPLETE")
    print(f"=" * 70)
    print(f"Next steps in Ubuntu:")
    print(f"1. Install TensorFlow: pip install tensorflow==2.15.0")
    print(f"2. Train enhanced GAN: python scripts/train_enhanced_gan.py")
    print(f"3. Generate data: python scripts/generate_enhanced_gan.py")
    print(f"4. Validate results: python scripts/validate_improvements.py")
    print(f"=" * 70) 