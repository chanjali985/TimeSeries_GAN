import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
import os
import json
from sklearn.model_selection import train_test_split

# --- Load Configuration ---
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

SEQUENCE_PATH = os.path.join('data', 'timegan_sequences.npy')
sequences = np.load(SEQUENCE_PATH)
seq_len = sequences.shape[1]
input_dim = len(config['features'])
hidden_dim = config['hidden_dim']
noise_dim = config['noise_dim']
batch_size = config['batch_size']
epochs = config['epochs']
load_conditions = config['load_conditions']
conditioning_weight = config['training']['conditioning_weight']

# --- Separate Data and Conditions ---
data = sequences[:, :, :input_dim].astype(np.float32)
load_conditions_data = sequences[:, 0, -1:].astype(np.float32) * 100.0  # Rescale to percentage

# --- Split Data ---
train_data, val_data, train_cond, val_cond = train_test_split(
    data, load_conditions_data, test_size=config['training']['validation_split'], random_state=42
)
print(f"[INFO] Training samples: {len(train_data)}, Validation samples: {len(val_data)}")

# --- LSTM Block ---
def make_lstm_block(input_size, output_size, name=None):
    inp = Input(shape=(seq_len, input_size))
    x = layers.LSTM(hidden_dim, return_sequences=True)(inp)
    x = layers.LSTM(hidden_dim // 2, return_sequences=True)(x)
    x = layers.GaussianNoise(0.05)(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.2)(x)
    out = layers.TimeDistributed(layers.Dense(output_size))(x)
    return Model(inp, out, name=name)

# --- Model Components ---
embedder = make_lstm_block(input_dim, hidden_dim, name='Embedder')
recovery = make_lstm_block(hidden_dim, input_dim, name='Recovery')
generator = make_lstm_block(noise_dim + 1, hidden_dim, name='Generator')
supervisor = make_lstm_block(hidden_dim, hidden_dim, name='Supervisor')
discriminator = make_lstm_block(hidden_dim + 1, 1, name='Discriminator')

# --- Optimizers ---
opt_e = tf.keras.optimizers.Adam(1e-4, clipnorm=1.0)
opt_g = tf.keras.optimizers.Adam(1e-4, clipnorm=1.0)
opt_d = tf.keras.optimizers.Adam(5e-5, clipnorm=1.0)

@tf.function
def train_step(real_x, load_cond):
    norm_cond = load_cond / 100.0
    cond_seq = tf.repeat(norm_cond[:, tf.newaxis, :], seq_len, axis=1)
    
    # Embedder/Recovery
    with tf.GradientTape() as tape:
        h = embedder(real_x)
        x_tilde = recovery(h)
        e_loss = tf.reduce_mean(tf.square(real_x - x_tilde))
    grads = tape.gradient(e_loss, embedder.trainable_variables + recovery.trainable_variables)
    opt_e.apply_gradients(zip(grads, embedder.trainable_variables + recovery.trainable_variables))

    # Generator/Supervisor
    z = tf.random.normal([tf.shape(real_x)[0], seq_len, noise_dim])
    z_input = tf.concat([cond_seq, z], axis=-1)
    with tf.GradientTape() as tape:
        h_fake = generator(z_input)
        h_fake_sup = supervisor(h_fake)
        x_hat = recovery(h_fake_sup)
        y_fake = discriminator(tf.concat([h_fake_sup, cond_seq], axis=-1))
        g_loss_adv = tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.ones_like(y_fake) * 0.9, y_fake))
        g_loss_recon = tf.reduce_mean(tf.square(x_hat - real_x))
        predicted_cpu_mean = tf.reduce_mean(x_hat[:, :, 0] * 100.0, axis=1)
        load_alignment_loss = tf.reduce_mean(tf.square(predicted_cpu_mean - load_cond[:, 0]))
        g_loss = g_loss_adv + 10.0 * g_loss_recon + conditioning_weight * load_alignment_loss

    grads = tape.gradient(g_loss, generator.trainable_variables + supervisor.trainable_variables)
    opt_g.apply_gradients(zip(grads, generator.trainable_variables + supervisor.trainable_variables))

    # Discriminator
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
    opt_d.apply_gradients(zip(grads, discriminator.trainable_variables))

    return e_loss, g_loss, d_loss, load_alignment_loss

@tf.function
def validation_step(real_x, load_cond):
    norm_cond = load_cond / 100.0
    cond_seq = tf.repeat(norm_cond[:, tf.newaxis, :], seq_len, axis=1)
    z = tf.random.normal([tf.shape(real_x)[0], seq_len, noise_dim])
    z_input = tf.concat([cond_seq, z], axis=-1)
    h_fake = generator(z_input)
    h_fake_sup = supervisor(h_fake)
    x_hat = recovery(h_fake_sup)
    predicted_cpu_mean = tf.reduce_mean(x_hat[:, :, 0] * 100.0, axis=1)
    return tf.reduce_mean(tf.square(predicted_cpu_mean - load_cond[:, 0]))

# --- Training Loop ---
best_val_loss = float('inf')
patience = 20
wait = 0
best_epoch = 0

print("[INFO] Starting TimeGAN training...")
for epoch in range(epochs):
    idx = np.random.permutation(len(train_data))
    e_loss_list, g_loss_list, d_loss_list, cond_loss_list = [], [], [], []
    for i in range(0, len(train_data), batch_size):
        if i + batch_size > len(train_data):
            continue
        x_batch = train_data[idx[i:i+batch_size]]
        c_batch = train_cond[idx[i:i+batch_size]]
        e, g, d, cond = train_step(x_batch, c_batch)
        e_loss_list.append(e.numpy())
        g_loss_list.append(g.numpy())
        d_loss_list.append(d.numpy())
        cond_loss_list.append(cond.numpy())

    val_cond_loss_list = []
    for i in range(0, len(val_data), batch_size):
        if i + batch_size > len(val_data):
            continue
        x_batch = val_data[i:i+batch_size]
        c_batch = val_cond[i:i+batch_size]
        cond_loss = validation_step(x_batch, c_batch)
        val_cond_loss_list.append(cond_loss.numpy())

    val_cond_loss = np.mean(val_cond_loss_list) if val_cond_loss_list else float('inf')
    print(f"Epoch {epoch+1}/{epochs} | Gen: {np.mean(g_loss_list):.4f} | Val Cond: {val_cond_loss:.4f} | Embedder: {np.mean(e_loss_list):.4f} | Disc: {np.mean(d_loss_list):.4f} | Cond: {np.mean(cond_loss_list):.4f}")

    if val_cond_loss < best_val_loss:
        best_val_loss = val_cond_loss
        generator.save('models/timegan_generator_best.h5')
        best_epoch = epoch + 1
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print(f"[INFO] Early stopping at epoch {epoch+1}")
            break

# --- Save Models ---
os.makedirs('models', exist_ok=True)
embedder.save('models/timegan_embedder.h5')
recovery.save('models/timegan_recovery.h5')
generator.save('models/timegan_generator.h5')
supervisor.save('models/timegan_supervisor.h5')
discriminator.save('models/timegan_discriminator.h5')
print("[INFO] All models saved successfully.")