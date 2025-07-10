import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
import os
import json
import pandas as pd

# Load config
CONFIG_PATH = os.path.join('config', 'timegan_config.json')
with open(CONFIG_PATH) as f:
    config = json.load(f)

SEQUENCE_PATH = os.path.join('data', 'timegan_sequences.npy')
sequences = np.load(SEQUENCE_PATH)  # shape: (num_sequences, seq_len, num_features)
seq_len = sequences.shape[1]
input_dim = sequences.shape[2]  # Automatically matches the number of features in the data (including condition)
hidden_dim = config['hidden_dim']
noise_dim = config['noise_dim']
batch_size = 128
epochs = config['epochs']

# --- Use separate optimizers for each network group, with gradient clipping ---
optimizer_embedder = tf.keras.optimizers.Adam(1e-4, clipnorm=1.0)
optimizer_generator = tf.keras.optimizers.Adam(1e-4, clipnorm=1.0)
optimizer_discriminator = tf.keras.optimizers.Adam(1e-6, clipnorm=1.0)

# --- TimeGAN Core Networks (all take input_dim as input) ---
def make_embedder():
    inp = Input(shape=(seq_len, input_dim))
    x = layers.LSTM(hidden_dim, return_sequences=True)(inp)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.TimeDistributed(layers.Dense(hidden_dim))(x)
    return Model(inp, out, name='Embedder')

def make_recovery():
    inp = Input(shape=(seq_len, hidden_dim))
    x = layers.LSTM(hidden_dim, return_sequences=True)(inp)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.TimeDistributed(layers.Dense(input_dim))(x)
    return Model(inp, out, name='Recovery')

def make_generator():
    inp = Input(shape=(seq_len, noise_dim))
    x = layers.LSTM(hidden_dim, return_sequences=True)(inp)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.TimeDistributed(layers.Dense(hidden_dim))(x)
    return Model(inp, out, name='Generator')

def make_supervisor():
    inp = Input(shape=(seq_len, hidden_dim))
    x = layers.LSTM(hidden_dim, return_sequences=True)(inp)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.TimeDistributed(layers.Dense(hidden_dim))(x)
    return Model(inp, out, name='Supervisor')

def make_discriminator():
    inp = Input(shape=(seq_len, hidden_dim))
    x = layers.LSTM(24, return_sequences=True)(inp)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Flatten()(x)
    out = layers.Dense(1)(x)
    out = layers.LeakyReLU(0.2)(out)
    return Model(inp, out, name='Discriminator')

embedder = make_embedder()
recovery = make_recovery()
generator = make_generator()
supervisor = make_supervisor()
discriminator = make_discriminator()

@tf.function
def train_step(real_seq):
    # 1. Embedding and recovery (autoencoder)
    with tf.GradientTape() as tape:
        h = embedder(real_seq)
        x_tilde = recovery(h)
        e_loss = tf.reduce_mean(tf.losses.mse(real_seq, x_tilde))
    grads = tape.gradient(e_loss, embedder.trainable_variables + recovery.trainable_variables)
    optimizer_embedder.apply_gradients(zip(grads, embedder.trainable_variables + recovery.trainable_variables))

    # 2. Generator and supervisor (adversarial + supervised) - 1 update per batch
    z = tf.random.normal([batch_size, seq_len, noise_dim])
    with tf.GradientTape() as tape:
        h_fake = generator(z)
        h_fake_sup = supervisor(h_fake)
        y_fake = discriminator(h_fake_sup)
        g_loss = tf.reduce_mean(tf.losses.binary_crossentropy(tf.ones_like(y_fake)*0.9, y_fake))  # label smoothing
    grads = tape.gradient(g_loss, generator.trainable_variables + supervisor.trainable_variables)
    optimizer_generator.apply_gradients(zip(grads, generator.trainable_variables + supervisor.trainable_variables))

    # 3. Discriminator
    z = tf.random.normal([batch_size, seq_len, noise_dim])
    with tf.GradientTape() as tape:
        h_real = embedder(real_seq)
        y_real = discriminator(h_real)
        h_fake = generator(z)
        h_fake_sup = supervisor(h_fake)
        y_fake = discriminator(h_fake_sup)
        d_loss_real = tf.reduce_mean(tf.losses.binary_crossentropy(tf.ones_like(y_real)*0.9, y_real))  # label smoothing
        d_loss_fake = tf.reduce_mean(tf.losses.binary_crossentropy(tf.zeros_like(y_fake)+0.1, y_fake))  # label smoothing
        d_loss = d_loss_real + d_loss_fake
    grads = tape.gradient(d_loss, discriminator.trainable_variables)
    optimizer_discriminator.apply_gradients(zip(grads, discriminator.trainable_variables))

    return e_loss, g_loss, d_loss

print('[INFO] Starting Conditional TimeGAN training...')
for epoch in range(epochs):
    idx = np.random.permutation(len(sequences))
    losses = []
    for i in range(0, len(sequences) - batch_size, batch_size):
        batch = sequences[idx[i:i+batch_size]]
        
        # 1. Embedding and recovery (autoencoder) - always train
        with tf.GradientTape() as tape:
            h = embedder(batch)
            x_tilde = recovery(h)
            e_loss = tf.reduce_mean(tf.losses.mse(batch, x_tilde))
        grads = tape.gradient(e_loss, embedder.trainable_variables + recovery.trainable_variables)
        optimizer_embedder.apply_gradients(zip(grads, embedder.trainable_variables + recovery.trainable_variables))

        # 2. Generator and supervisor (adversarial + supervised) - train 2-3 times per batch
        for _ in range(2):  # Train generator twice
            z = tf.random.normal([batch_size, seq_len, noise_dim])
            with tf.GradientTape() as tape:
                h_fake = generator(z)
                h_fake_sup = supervisor(h_fake)
                y_fake = discriminator(h_fake_sup)
                g_loss = tf.reduce_mean(tf.losses.binary_crossentropy(tf.ones_like(y_fake)*0.9, y_fake))  # label smoothing
            grads = tape.gradient(g_loss, generator.trainable_variables + supervisor.trainable_variables)
            optimizer_generator.apply_gradients(zip(grads, generator.trainable_variables + supervisor.trainable_variables))

        # 3. Discriminator - train less often
        if i % (batch_size * 2) == 0:  # Train discriminator every 2 batches
            z = tf.random.normal([batch_size, seq_len, noise_dim])
            with tf.GradientTape() as tape:
                h_real = embedder(batch)
                y_real = discriminator(h_real)
                h_fake = generator(z)
                h_fake_sup = supervisor(h_fake)
                y_fake = discriminator(h_fake_sup)
                d_loss_real = tf.reduce_mean(tf.losses.binary_crossentropy(tf.ones_like(y_real)*0.9, y_real))  # label smoothing
                d_loss_fake = tf.reduce_mean(tf.losses.binary_crossentropy(tf.zeros_like(y_fake)+0.1, y_fake))  # label smoothing
                d_loss = d_loss_real + d_loss_fake
            grads = tape.gradient(d_loss, discriminator.trainable_variables)
            optimizer_discriminator.apply_gradients(zip(grads, discriminator.trainable_variables))
        else:
            d_loss = tf.constant(0.0)  # Placeholder for logging
        
        losses.append((e_loss.numpy(), g_loss.numpy(), d_loss.numpy()))
    
    mean_e, mean_g, mean_d = np.mean(losses, axis=0)
    print(f'Epoch {epoch+1}/{epochs} | Embedder Loss: {mean_e:.4f} | Generator Loss: {mean_g:.4f} | Discriminator Loss: {mean_d:.4f}')

os.makedirs('models', exist_ok=True)
embedder.save('models/timegan_embedder.h5')
recovery.save('models/timegan_recovery.h5')
generator.save('models/timegan_generator.h5')
supervisor.save('models/timegan_supervisor.h5')
discriminator.save('models/timegan_discriminator.h5')
print('[INFO] Conditional TimeGAN models saved.')

# Check real data min/max
df = pd.read_csv('data/processed_data.csv')
print(df['memory'].min(), df['memory'].max())
print(df['power'].min(), df['power'].max())

# df_raw = pd.read_csv(RAW_PATH)
# print("--- Raw Data Statistics ---")
# print(df_raw[['memory', 'power']].describe())

# Denormalize
# synthetic_flat = scaler.inverse_transform(synthetic.reshape(-1, len(FEATURES)))
# syn_df = pd.DataFrame(synthetic_flat, columns=FEATURES)

# --- DIAGNOSTIC: Print synthetic stats after inverse transform ---
# print('--- Synthetic Data After Inverse Transform ---')
# print(syn_df.describe()) 