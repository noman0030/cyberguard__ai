# 🛡️ CyberGuard AI

> **Intelligent Network Intrusion Detection System powered by Machine Learning**

CyberGuard AI detects cyber attacks in network traffic by analyzing 41 connection-level features using multiple ML models. It classifies traffic as Normal or one of four attack types (DoS, Probe, R2L, U2R), achieving **99%+ accuracy** with ensemble methods.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 🎯 Problem Statement

Cybersecurity teams face **millions** of network events daily. Manual inspection is impossible. CyberGuard AI automates threat detection by learning patterns from network traffic data — identifying attacks in real-time with high precision.

---

## 🔬 Attack Types Detected

| Attack | What It Does | Real-World Example |
|--------|-------------|-------------------|
| **DoS** | Floods server to crash it | DDoS on a banking website |
| **Probe** | Scans for vulnerabilities | Nmap port scanning |
| **R2L** | Remote unauthorized access | Brute-force SSH login |
| **U2R** | Escalate to root/admin | Buffer overflow exploit |

---

## 📊 Results

### Model Comparison
Three ML models are trained and compared:

![Model Comparison](outputs/model_comparison.png)

### Attack Distribution
Realistic class distribution modeled after NSL-KDD benchmark:

![Attack Distribution](outputs/attack_distribution.png)

### Confusion Matrix
Per-class accuracy breakdown:

![Confusion Matrix](outputs/confusion_random_forest.png)

### Feature Importance
Which network features matter most for detection:

![Feature Importance](outputs/feature_importance.png)

### Per-Attack Detection Radar
How well each model detects each attack type:

![Detection Radar](outputs/attack_detection_radar.png)

---

## 🏗️ Architecture

```
Network Traffic Data (41 features per connection)
         │
         ▼
    ┌─────────────┐
    │ Preprocessing │ ← StandardScaler normalization
    └──────┬──────┘
           │
    ┌──────┴──────┐
    │              │
    ▼              ▼
┌──────────┐ ┌──────────┐ ┌──────────────┐
│  Random  │ │ XGBoost  │ │   Neural     │
│  Forest  │ │ (Boost)  │ │   Network    │
│ 200 trees│ │ 200 iter │ │ 128→64→32   │
└────┬─────┘ └────┬─────┘ └──────┬───────┘
     │             │              │
     └──────┬──────┘──────────────┘
            │
     ┌──────┴──────┐
     │  Comparison  │ → Accuracy, F1-Score, Confusion Matrix
     │  Dashboard   │ → Feature Importance, Radar Charts
     └─────────────┘
```

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/cyberguard-ai.git
cd cyberguard-ai
pip install -r requirements.txt
```

### Run

```bash
python cyberguard_ai.py
```

This generates the dataset, trains all three models, and produces all visualizations in `outputs/`.

### Use Your Own Data

```python
from cyberguard_ai import CyberGuardAI, CyberVisualizer
import pandas as pd

# Load your NSL-KDD format data
df = pd.read_csv("your_network_data.csv")

# Train & evaluate
guard = CyberGuardAI(df)
guard.train_random_forest()
guard.train_xgboost()
guard.train_neural_network()

# Visualize
viz = CyberVisualizer()
viz.plot_model_comparison(guard.results, save_path="comparison.png")
```

---

## 📁 Project Structure

```
cyberguard-ai/
├── cyberguard_ai.py       # Core: dataset + models + visualizations
├── requirements.txt       # Dependencies
├── outputs/               # Generated results
│   ├── network_traffic.csv
│   ├── model_comparison.png
│   ├── attack_distribution.png
│   ├── confusion_*.png
│   ├── feature_importance.png
│   ├── feature_correlation.png
│   ├── attack_detection_radar.png
│   └── results_summary.json
└── README.md
```

---

## 🧪 Models Explained

| Model | How It Works | Strengths |
|-------|-------------|-----------|
| **Random Forest** | Ensemble of 200 decision trees, each votes on the class | Robust, handles imbalanced data, gives feature importance |
| **XGBoost** | Sequential boosting — each tree fixes previous tree's errors | State-of-the-art for tabular data, very fast |
| **Neural Network** | 3 hidden layers (128→64→32 neurons) with ReLU activation | Captures complex non-linear patterns |

---

## 🔮 Future Work

- [ ] Real-time packet capture with Scapy
- [ ] Deep Learning with LSTM for sequence-based detection
- [ ] Streamlit dashboard for live monitoring
- [ ] Anomaly detection with Autoencoders (unsupervised)
- [ ] Integration with SIEM tools (Splunk, ELK Stack)
- [ ] Adversarial robustness testing

---

## 📚 References

- Tavallaee, M. et al. (2009). *A Detailed Analysis of the KDD CUP 99 Data Set.* IEEE Symposium on Computational Intelligence for Security and Defense Applications.
- NSL-KDD Dataset — Canadian Institute for Cybersecurity.
- Chen, T., Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD 2016.

---

## 📜 License

MIT License — free to use, modify, and share.

---

<p align="center">
  Made with 🛡️ and Scikit-Learn<br>
  <i>Defending networks with intelligence.</i>
</p>
