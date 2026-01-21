from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import os

app = Flask(__name__)
CORS(app)

# Global variables for model and scaler
model = None
scaler = None

# Class labels
CLASS_LABELS = ['AC Voltage', 'DC Voltage', 'Resistance', 'AC Current', 'DC Current']

# Device identification mappings
DEVICE_PATTERNS = {
    'DC Voltage': [
        (lambda x: 1.2 < x < 1.7, 'AA/AAA Battery', 'Standard alkaline battery'),
        (lambda x: 3.0 < x < 4.2, 'Lithium Battery', 'Li-ion/LiPo cell'),
        (lambda x: 1.5 < x < 2.5, 'LED (Red/Yellow)', 'Forward voltage typical for red/yellow LED'),
        (lambda x: 2.5 < x < 4, 'LED (Blue/White)', 'Higher forward voltage LED'),
        (lambda x: 8 < x < 13, '12V Battery/Supply', 'Car battery or power supply'),
        (lambda x: True, 'DC Voltage Source', 'Generic DC voltage')
    ],
    'Resistance': [
        (lambda x: x < 10, 'Wire/Short Circuit', 'Very low resistance'),
        (lambda x: 10 <= x < 1000, 'Low-value Resistor', 'Power resistor or wire'),
        (lambda x: 1000 <= x < 5000, 'Standard Resistor', 'Common resistor value'),
        (lambda x: x >= 5000, 'High-value Resistor', 'Pull-up/pull-down resistor'),
        (lambda x: True, 'Resistive Component', 'Generic resistor')
    ],
    'DC Current': [
        (lambda x: x < 0.05, 'LED Circuit', 'Typical LED current draw'),
        (lambda x: 0.05 < x < 0.5, 'Small Sensor/IC', 'Low power device'),
        (lambda x: 0.5 < x < 2, 'Motor/Actuator', 'Medium power device'),
        (lambda x: x > 2, 'High Power Device', 'Motor or heater'),
        (lambda x: True, 'DC Load', 'Generic DC current consumer')
    ],
    'AC Voltage': [
        (lambda x: 110 < x < 130, 'US Mains Power', '120V AC @ 60Hz household'),
        (lambda x: 200 < x < 250, 'EU/Asia Mains Power', '230V AC @ 50Hz household'),
        (lambda x: 5 < x < 24, 'AC Transformer', 'Low voltage AC supply'),
        (lambda x: True, 'AC Voltage Source', 'Generic AC voltage')
    ],
    'AC Current': [
        (lambda x: x < 0.1, 'Small AC Load', 'Low power AC device'),
        (lambda x: 0.1 < x < 5, 'Medium AC Load', 'Household appliance'),
        (lambda x: x > 5, 'High Power AC Load', 'Heavy machinery or heater'),
        (lambda x: True, 'AC Load', 'Generic AC current consumer')
    ]
}

def load_ml_model():
    """Load the trained TensorFlow model and scaler"""
    global model, scaler
    
    try:
        # Load model
        if os.path.exists('backend/model/multimeter_model.h5'):
            model = keras.models.load_model('backend/model/multimeter_model.h5')
            print("Model loaded successfully")
        else:
            print("Warning: Model file not found. Using fallback classification.")
            return False
        
        # Load scaler
        if os.path.exists('backend/scaler.pkl'):
            with open('backend/scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            print("Scaler loaded successfully")
        else:
            print("Warning: Scaler not found.")
            return False
            
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def extract_features(signal):
    """Extract features from signal for ML classification"""
    signal = np.array(signal)
    
    features = []
    
    # Mean value
    features.append(np.mean(signal))
    
    # Standard deviation
    features.append(np.std(signal))
    
    # Peak-to-peak
    features.append(np.max(signal) - np.min(signal))
    
    # RMS (Root Mean Square)
    features.append(np.sqrt(np.mean(signal**2)))
    
    # FFT maximum (frequency domain)
    fft = np.fft.fft(signal)
    features.append(np.max(np.abs(fft[:len(fft)//2])))
    
    # Zero crossings
    zero_crossings = np.sum(np.diff(np.sign(signal - np.mean(signal))) != 0)
    features.append(zero_crossings)
    
    return np.array(features).reshape(1, -1)

def classify_with_ml(signal):
    """Classify signal using ML model"""
    if model is None or scaler is None:
        return fallback_classification(signal)
    
    try:
        # Extract features
        features = extract_features(signal)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Predict
        predictions = model.predict(features_scaled, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        return CLASS_LABELS[predicted_class], confidence
    except Exception as e:
        print(f"ML classification error: {e}")
        return fallback_classification(signal)

def fallback_classification(signal):
    """Fallback rule-based classification if ML fails"""
    signal = np.array(signal)
    mean_val = np.mean(signal)
    std_val = np.std(signal)
    rms = np.sqrt(np.mean(signal**2))
    min_val = np.min(signal)
    max_val = np.max(signal)
    
    zero_crossings = np.sum(np.diff(np.sign(signal - mean_val)) != 0)
    zero_cross_ratio = zero_crossings / len(signal)
    has_negative = min_val < -1
    large_swing = (max_val - min_val) > abs(mean_val) * 2
    
    # AC Detection
    if has_negative or (zero_cross_ratio > 0.3 and large_swing):
        if rms > 50:
            return 'AC Voltage', 0.85
        else:
            return 'AC Current', 0.82
    
    # Resistance (check FIRST - high values)
    if abs(mean_val) > 100:
        return 'Resistance', 0.80
    
    # DC Voltage (0.5-100V range)
    if 0.5 < abs(mean_val) <= 100:
        return 'DC Voltage', 0.83
    
    # DC Current (everything else)
    return 'DC Current', 0.78

def identify_device(measurement_type, reading):
    """Identify specific device based on measurement type and value"""
    if measurement_type not in DEVICE_PATTERNS:
        return 'Unknown Device', 'Cannot identify component'
    
    for condition, device_name, description in DEVICE_PATTERNS[measurement_type]:
        if condition(reading):
            return device_name, description
    
    return 'Unknown Device', 'Cannot identify component'

def calculate_reading(signal, measurement_type):
    """Calculate the actual reading value"""
    signal = np.array(signal)
    
    if 'AC' in measurement_type:
        # RMS for AC signals
        return np.sqrt(np.mean(signal**2))
    elif 'Resistance' in measurement_type:
        return abs(np.mean(signal))
    else:
        return abs(np.mean(signal))

def get_unit(measurement_type):
    """Get appropriate unit for measurement type"""
    units = {
        'AC Voltage': 'V AC',
        'DC Voltage': 'V DC',
        'Resistance': 'Ω',
        'AC Current': 'A AC',
        'DC Current': 'A DC'
    }
    return units.get(measurement_type, 'V')

@app.route('/analyze', methods=['POST'])
def analyze_signal():
    """Main endpoint for signal analysis"""
    try:
        data = request.json
        signal = np.array(data['signal'])
        
        if len(signal) == 0:
            return jsonify({'error': 'Empty signal'}), 400
        
        # Classify signal type using ML
        predicted_class, confidence = classify_with_ml(signal)
        
        # Calculate reading
        reading = calculate_reading(signal, predicted_class)
        
        # Identify specific device
        device, description = identify_device(predicted_class, reading)
        
        # Calculate additional features for display
        mean_val = np.mean(signal)
        std_val = np.std(signal)
        rms_val = np.sqrt(np.mean(signal**2))
        
        return jsonify({
            'type': predicted_class,
            'confidence': float(confidence),
            'reading': float(round(reading, 2)),
            'unit': get_unit(predicted_class),
            'device': device,
            'description': description,
            'features': {
                'mean': float(round(mean_val, 2)),
                'std': float(round(std_val, 2)),
                'rms': float(round(rms_val, 2))
            }
        })
        
    except Exception as e:
        print(f"Error in analyze_signal: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None
    })

@app.route('/')
def index():
    """Serve info page"""
    return jsonify({
        'message': 'Smart Multimeter API',
        'version': '1.0',
        'endpoints': {
            '/analyze': 'POST - Analyze signal data',
            '/health': 'GET - Health check'
        }
    })

if __name__ == '__main__':
    print("Starting Smart Multimeter Backend...")
    print("-" * 50)
    
    # Load ML model
    model_loaded = load_ml_model()
    
    if model_loaded:
        print("Using ML-based classification")
    else:
        print("Using fallback rule-based classification")
    
    print("-" * 50)
    print("Backend ready on http://localhost:5000")
    print("Endpoints:")
    print("  POST /analyze - Analyze signal")
    print("  GET /health - Health check")
    print("-" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)