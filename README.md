# 🏦 FinPulse: Enterprise Customer Analytics & Decision Platform

> An end-to-end Deep Learning & Decision-Support platform for retail banking to forecast customer attrition risk (Classification), estimate customer valuation (Regression), and automate targeted retention strategies.

---

## 🌟 Key Features

* **🎯 Real-Time Risk Assessment (Single Customer)**: Instant churn risk probability scoring with visual risk gauges (Low, Moderate, High).
* **🔍 Explainable AI (XAI) Risk Drivers**: Automated detection of underlying attrition drivers (e.g., Inactivity, single-product exposure with high balance, demographic brackets).
* **💼 Strategic Retention Engine**: Tailored business action plans for bank relationship managers to prevent customer churn.
* **💰 Income & Valuation Forecasting**: Deep regression engine predicting estimated annual salary and segmenting into wealth tiers.
* **📁 Batch Processing (CSV Upload)**: Bulk scoring of thousands of customer records simultaneously with instant CSV report download.
* **📊 Model Benchmark & ROI**: Comprehensive comparative evaluation of Artificial Neural Networks (ANN) against Tree Ensembles (Random Forest, XGBoost).

---

## 🏗️ Architecture & Pipeline

```
[Customer Data] ──► [OneHot / Label Encoders] ──► [StandardScaler] ──► [Deep ANN (Keras)] ──► [Streamlit UI & Decision Engine]
```

### 🧠 Model Specifications

| Task | Target Variable | Architecture | Loss Function | Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Classification** | `Exited` (0/1) | ANN (Dense 64 -> Dense 32 -> Dense 1 [Sigmoid]) | Binary Crossentropy | Accuracy / ROC-AUC |
| **Regression** | `EstimatedSalary` | ANN (Dense 64 -> Dense 32 -> Dense 1 [Linear]) | Mean Absolute Error (MAE) | MAE |

---

## 📁 Repository Structure

```
├── app.py                              # Streamlit Web Application & Decision Engine
├── experiments.ipynb                   # Data preprocessing & Classification ANN training
├── salaryregression.ipynb              # Regression ANN training for salary prediction
├── prediction.ipynb                    # Prediction validation notebook
├── Churn_Modelling.csv                 # Retail banking customer dataset
├── model.h5                            # Trained classification model weights
├── regression_model.h5                 # Trained regression model weights
├── *.pkl                               # Preprocessing artifacts (Scalers, Encoders)
├── requirements.txt                    # Python dependencies
├── run_app.bat                         # 1-Click launcher script
└── .gitignore                          # Excluded files (venv, logs, cache)
```

---

## 🚀 Quick Start Guide

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Create and activate virtual environment
```bash
python -m venv venv
.\venv\Scripts\activate       # On Windows
# source venv/bin/activate    # On Linux/macOS
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the application
```bash
streamlit run app.py
```
*Access the platform at `http://localhost:8501`*

---

## 🛠️ Tech Stack

* **Deep Learning Framework**: TensorFlow / Keras
* **Data Science & Preprocessing**: Scikit-Learn, Pandas, NumPy
* **Frontend & Dashboard**: Streamlit
* **Telemetry & Monitoring**: TensorBoard
