import tensorflow as tf
import cv2
import numpy as np

print("SMART AGRICULTURE AI PROJECT")
print("-----------------------------")

print("TensorFlow:", tf.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)

print("Available GPUs:", tf.config.list_physical_devices('GPU'))

print("\nAI environment is working!")