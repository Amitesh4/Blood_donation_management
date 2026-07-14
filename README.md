# 🩸 Blood Donation Management & Prediction System

A full-stack machine learning application designed to manage donor records and predict blood donation eligibility using predictive modeling. This project bridges data science with a practical web interface, making it a complete end-to-end solution optimized for service-based and product-based enterprise workflows.

---

## 🚀 Key Features
* **Machine Learning Pipeline:** Employs trained classification models (`availability_model.pkl`, `scaler.pkl`) to predict donor eligibility based on historical datasets.
* **Modular Architecture:** Structured with a clear separation of concerns, separating the front-end components, application routing, utility functions, and model training workflows.
* **Dynamic Web Interface:** Provides an interactive dashboard for users to input parameters and receive real-time inference.

---

## 🛠️ Tech Stack & Tools
* **Backend Framework:** Python (Flask / Streamlit architecture)
* **Machine Learning:** Scikit-Learn, Pandas, NumPy
* **Version Control:** Git & GitHub

---

## 📁 Project Structure
```text
├── app/
│   ├── templates/     # UI/HTML layout components
│   ├── routes.py      # Application routing and request handling
│   └── utils.py       # Helper functions
├── ml/
│   ├── datasets/      # (Kept local) Training and testing data
│   ├── train_models.py# Script to preprocess data and train the ML models
│   ├── availability_model.pkl # Trained predictive model
│   └── scaler.pkl     # Standardized data scaler
├── .gitignore         # Prevents heavy datasets/caches from cluttering repository
├── run.py             # Main application entry point
└── README.md          # Project documentation
