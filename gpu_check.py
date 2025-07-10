import tensorflow as tf

print("TensorFlow version:", tf.__version__)
print(" GPU devices found:", tf.config.list_physical_devices('GPU'))

if tf.config.list_physical_devices('GPU'):
    print(" GPU is available and ready!")
else:
    print(" GPU not found. TensorFlow is using CPU.")
