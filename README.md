# Hospital Length of Stay Prediction (Custom SVR)

A web application built with **Streamlit** and **Python** to predict hospital patient length of stay (in days and hours) using a custom **Support Vector Regression (SVR)** model implemented from scratch via Quadratic Programming (`CVXOPT`).

---

## Overview

Accurate estimation of inpatient length of stay supports hospital bed management and clinical resource planning. Instead of relying solely on a black-box library regressor, this project implements an RBF-kernel Support Vector Regression solver (`SVR_QP`) directly using `cvxopt.solvers.qp`, paired with feature/target standardization (`scikit-learn`) and served through an interactive Streamlit web interface.

### Key Features
- **Custom SVR Implementation (`SVR_QP`)**: RBF kernel matrix computation and dual quadratic programming optimization built with NumPy and `cvxopt`.
- **Interactive Clinical Input Form**: Captures 15 patient attributes covering demographics, psychological history, blood/nutritional markers, and comorbidities.
- **Cached Model Inference**: Loads pre-trained serialized model and scalers (`joblib`) with `@st.cache_resource` for fast predictions.
- **Readable Output Summary**: Displays predicted length of stay in days and hours alongside detected clinical conditions and lab metrics.

---

## Input Features

| Category | Features |
| :--- | :--- |
| **General** | Gender (`gender`), Prior Readmissions (`rcount`) |
| **Psychological** | Major Psychological Disorder (`psychologicaldisordermajor`), Psychotherapy (`psychother`), Depression (`depress`), Substance Dependence (`substancedependence`) |
| **Blood & Nutrition** | Hemoglobin Issues (`hemo`), Iron Deficiency / Anemia (`irondef`), Hematocrit % (`hematocrit`), Blood Urea Nitrogen / BUN (`bloodureanitro`), Malnutrition (`malnutrition`) |
| **Other Medical** | End-Stage Renal Dialysis (`dialysisrenalendstage`), Pneumonia (`pneum`), Asthma (`asthma`), Fibrosis & Other Lung Conditions (`fibrosisandother`) |

---

## Tech Stack

- **Language:** Python 3.11+
- **Web Interface:** Streamlit
- **Machine Learning & Optimization:** Custom SVR (`CVXOPT`), `scikit-learn`, `joblib`
- **Data Processing:** NumPy, Pandas
- **Containerization:** Docker

---

## Project Structure

```text
length-of-stay-prediction-using-svr/
├── dep.py                 # Streamlit application & SVR_QP class definition
├── requirements.txt       # Python dependencies
├── model2.joblib          # Trained SVR_QP model artifact
├── scaler_X2.joblib       # Input feature scaler
├── scaler_y2.joblib       # Target value scaler
├── model/                 # Backup serialized model & scaler artifacts
├── Dockerfile             # Container build definition
├── .dockerignore
├── .gitignore
└── README.md
```

---

## Getting Started

### Option 1: Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/lofianrafi845/length-of-stay-prediction-using-svr.git
   cd length-of-stay-prediction-using-svr
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app**
   ```bash
   streamlit run dep.py
   ```
   Open `http://localhost:8501` in your browser.

### Option 2: Run with Docker

```bash
docker build -t length-of-stay-svr .
docker run -p 8501:8501 length-of-stay-svr
```
Then open `http://localhost:8501` in your browser.

---

## Disclaimer

> Prediction results from this application are intended for educational and analytical reference only and do not substitute professional medical advice or clinical judgment.
