import numpy as np
import pandas as pd
from scipy import signal as scipy_signal

def generate_ac_voltage(samples=1000, frequency=50, amplitude=230):
    t = np.linspace(0, 0.1, samples)
    sig = amplitude * np.sin(2 * np.pi * frequency * t) + np.random.normal(0, 2, samples)
    return sig

def generate_dc_voltage(samples=1000, voltage=12):
    sig = np.ones(samples) * voltage + np.random.normal(0, 0.3, samples)
    return sig

def generate_resistance(samples=1000, resistance=1000):
    sig = np.ones(samples) * resistance + np.random.normal(0, 5, samples)
    return sig

def generate_ac_current(samples=1000, frequency=50, amplitude=5):
    t = np.linspace(0, 0.1, samples)
    sig = amplitude * np.sin(2 * np.pi * frequency * t) + np.random.normal(0, 0.1, samples)
    return sig

def generate_dc_current(samples=1000, current=0.5):
    sig = np.ones(samples) * current + np.random.normal(0, 0.02, samples)
    return sig

def extract_features(sig):
    features = []
    features.append(np.mean(sig))
    features.append(np.std(sig))
    features.append(np.max(sig) - np.min(sig))
    features.append(np.sqrt(np.mean(sig**2)))
    
    fft = np.fft.fft(sig)
    features.append(np.max(np.abs(fft[:len(fft)//2])))
    
    zero_crossings = np.sum(np.diff(np.sign(sig - np.mean(sig))) != 0)
    features.append(zero_crossings)
    
    return features

def create_dataset(samples_per_class=500):
    data = []
    labels = []
    
    generators = [
        (generate_ac_voltage, 0, 'AC_VOLTAGE'),
        (generate_dc_voltage, 1, 'DC_VOLTAGE'),
        (generate_resistance, 2, 'RESISTANCE'),
        (generate_ac_current, 3, 'AC_CURRENT'),
        (generate_dc_current, 4, 'DC_CURRENT')
    ]
    
    for gen_func, label, name in generators:
        print(f"Generating {name}...")
        for _ in range(samples_per_class):
            sig = gen_func()
            features = extract_features(sig)
            data.append(features)
            labels.append(label)
    
    df = pd.DataFrame(data, columns=['mean', 'std', 'peak_to_peak', 'rms', 'fft_max', 'zero_crossings'])
    df['label'] = labels
    df.to_csv('dataset.csv', index=False)
    print(f"Dataset created: {len(df)} samples")
    return df

if __name__ == '__main__':
    create_dataset()
