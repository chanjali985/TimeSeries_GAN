# === train_timegan_enhanced.py (Enhanced TimeGAN Training) ===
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
