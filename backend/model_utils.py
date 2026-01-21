import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import os

def extract_features(signal):
    features = []
    features.append(np.mean(signal))
    features.append(np.std(signal))
    features.append(np.max(signal) - np.min(signal))
    features.append(np.sqrt(np.mean(signal**2)))
    
    fft = np.fft.fft(signal)
    features.append(np.max(np.abs(fft[:len(fft)//2])))
    
    zero_crossings = np.sum(np.diff(np.sign(signal - np.mean(signal))) != 0)
    features.append(zero_crossings)
    
    return np.array(features).reshape(1, -1)

def preprocess_signal(signal):
    features = extract_features(signal)
    
    try:
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        features = scaler.transform(features)
    except:
        pass
    
    return features

def load_model():
    if os.path.exists('multimeter_model.h5'):
        return keras.models.load_model('multimeter_model.h5')
    else:
        print("Model not found. Run train_model.py first.")
        return None
