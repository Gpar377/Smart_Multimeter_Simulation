# 🔌 AI-Based Smart Multimeter System

An intelligent multimeter simulator that uses Machine Learning to classify electrical signals and identify electronic components. Built with TensorFlow, Flask, and vanilla JavaScript.

![Smart Multimeter](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

- **ML-Powered Classification**: Neural network classifies 5 measurement types
  - AC Voltage
  - DC Voltage  
  - Resistance
  - AC Current
  - DC Current

- **Smart Device Identification**: Automatically identifies 15+ electronic components
  - LEDs (Red/Yellow, Blue/White)
  - Batteries (AA/AAA, Lithium, 12V)
  - Resistors (Low-value, Standard, High-value)
  - Motors and actuators
  - Mains power (US 120V, EU 230V)

- **Professional UI**: Multimeter-style interface with LCD display
- **Multiple Input Modes**: Presets, manual entry, CSV upload
- **Real-time Waveform Visualization**: Canvas-based signal plotting
- **Confidence Metrics**: ML classification confidence scores

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Modern web browser

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Gpar377/Smart_Multimeter_Simulation.git
cd Smart_Multimeter_Simulation
```

2. **Install Python dependencies**
```bash
cd backend
pip install -r requirements.txt
```

3. **Generate dataset and train model** (Optional - system works with fallback classification)
```bash
python generate_dataset.py
python train_model.py
```

4. **Start the backend server**
```bash
python app.py
```

5. **Open the frontend**
   - Open `frontend/index.html` in your web browser
   - Or use a local server:
   ```bash
   cd ../frontend
   python -m http.server 8000
   ```
   Then navigate to `http://localhost:8000`

## 📖 Usage

### Using Presets
1. Click on any device preset (LED, Battery, Resistor, etc.)
2. Click the red **ANALYZE** button in the center
3. View results: measurement type, device identification, and waveform

### Manual Input
1. Click **MANUAL** mode
2. Enter comma-separated voltage/current/resistance values
3. Click **ANALYZE**

### CSV Upload
1. Click **UPLOAD** mode
2. Select a CSV file with signal data
3. Click **ANALYZE**

## 🏗️ Project Structure

```
smart_multimeter/
├── backend/
│   ├── app.py                 # Flask API server
│   ├── generate_dataset.py    # Synthetic data generation
│   ├── train_model.py         # ML model training
│   ├── model_utils.py         # Feature extraction utilities
│   ├── requirements.txt       # Python dependencies
│   └── model/                 # Trained models (generated)
├── frontend/
│   └── index.html            # Web interface
└── sample_data/              # Example CSV files
    ├── led_red.csv
    ├── battery_aa.csv
    └── resistor_1k.csv
```

## 🧠 How It Works

### Signal Classification
1. **Feature Extraction**: Extracts 6 features from input signal
   - Mean, Standard Deviation, Peak-to-Peak
   - RMS (Root Mean Square)
   - FFT Maximum (frequency domain)
   - Zero Crossings

2. **ML Classification**: Dense Neural Network (64-32-5 architecture)
   - Trained on 2500 synthetic samples
   - Achieves ~95% accuracy on test data

3. **Fallback Logic**: Rule-based classification when ML model unavailable
   - Detects AC signals via negative values or zero-crossings
   - Classifies based on value ranges and signal characteristics

### Device Identification
Pattern matching based on measurement type and value:
- **DC Voltage**: 1.5V → AA Battery, 3.7V → Lithium Battery, 2.0V → Red LED
- **Resistance**: 1kΩ → Standard Resistor, 10kΩ → High-value Resistor
- **AC Voltage**: 120V → US Mains, 230V → EU Mains

## 🔧 API Endpoints

### POST /analyze
Analyzes electrical signal data

**Request:**
```json
{
  "signal": [1.5, 1.51, 1.49, 1.5, ...]
}
```

**Response:**
```json
{
  "type": "DC Voltage",
  "confidence": 0.83,
  "reading": 1.5,
  "unit": "V DC",
  "device": "AA/AAA Battery",
  "description": "Standard alkaline battery",
  "features": {
    "mean": 1.50,
    "std": 0.01,
    "rms": 1.50
  }
}
```

### GET /health
Health check endpoint

## 📊 Model Performance

- **Training Samples**: 2500 (500 per class)
- **Test Accuracy**: ~95%
- **Model Size**: ~50KB (.h5 format)
- **Inference Time**: <10ms per sample

## 🛠️ Technologies Used

- **Backend**: Python, Flask, TensorFlow/Keras, NumPy, Pandas, scikit-learn
- **Frontend**: HTML5, CSS3, Vanilla JavaScript, Canvas API
- **ML**: Dense Neural Network, StandardScaler normalization

## 📝 Sample Data Format

CSV files should contain one value per line:
```
1.5
1.51
1.49
1.5
...
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.

## 👨‍💻 Author

**Gpar377**
- GitHub: [@Gpar377](https://github.com/Gpar377)

## 🙏 Acknowledgments

- TensorFlow team for the ML framework
- Flask team for the web framework
- Inspired by real multimeter functionality

---

⭐ Star this repo if you find it useful!
