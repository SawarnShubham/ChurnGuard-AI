# 🛡️ ChurnGuard AI – Customer Churn Prediction System

ChurnGuard AI is an end-to-end machine learning application designed to predict customer churn in the telecommunications industry. The system identifies customers likely to leave a service, enabling businesses to take proactive retention measures and minimize revenue loss.

This project demonstrates practical machine learning engineering with modular architecture, model deployment, preprocessing pipelines, and an interactive Streamlit dashboard.

---

## 🚀 Project Overview

Customer churn is one of the most critical business challenges in subscription-based industries. Losing existing customers is significantly more expensive than retaining them.

This project solves that problem using machine learning by analyzing telecom customer behavior and predicting churn risk.

### Business Objective
- Detect customers likely to churn
- Enable proactive customer retention
- Reduce business revenue loss
- Support decision-making with predictive analytics

---

## 📊 Model Performance

The model was optimized to prioritize **Recall**, because missing an actual churner is more costly than incorrectly flagging a loyal customer.

| Metric | Score |
|--------|-------|
| Accuracy | 69% |
| Recall | 87% |
| F1 Score | 0.62 |

### Why Recall Matters
In churn prediction:

- **False Negative:** Customer leaves but model predicts they will stay → Business loss
- **False Positive:** Loyal customer predicted as churn risk → Minor intervention cost

Hence, recall was prioritized over raw accuracy.

---

## ✨ Features

- End-to-end ML pipeline
- Data preprocessing and cleaning
- Feature engineering
- Class imbalance handling with SMOTE
- XGBoost classification model
- Model artifact serialization
- Interactive Streamlit dashboard
- Real-time churn prediction
- Modular Python architecture

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Libraries
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Imbalanced-Learn
- Streamlit
- Pickle

### Tools
- Jupyter Notebook
- VS Code
- Git & GitHub

---

## 📁 Project Structure

```text
CHURNGUARD-AI/
│
├── app/
│   └── app.py                     # Streamlit dashboard
│
├── data/
│   ├── processed/
│   │   └── telco_churn_cleaned.csv
│   │
│   └── raw/
│       └── telco-customer-churn.csv
│
├── models/
│   ├── churn_model.pkl
│   ├── model_columns.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── 01_exploration.ipynb
│   └── 02_modeling.ipynb
│
├── src/
│   ├── data_loader.py
│   └── processor.py
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/SawarnShubham/ChurnGuard-AI.git
cd ChurnGuard-AI
```

### Create Virtual Environment

```bash
python -m venv venv
```

Activate environment:

**Windows**
```bash
venv\Scripts\activate
```

**Mac/Linux**
```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Launch the Streamlit dashboard:

```bash
streamlit run app/app.py
```

---

## 🔬 Machine Learning Workflow

### 1. Data Collection
Dataset used:
**Telco Customer Churn Dataset**

Contains customer attributes such as:
- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Phone Service
- Internet Service
- Contract Type
- Payment Method
- Monthly Charges
- Total Charges
- Churn

---

### 2. Data Preprocessing
Performed preprocessing steps:

- Missing value handling
- Data cleaning
- Binary encoding
- One-hot encoding
- Feature scaling
- Processed dataset generation

---

### 3. Handling Class Imbalance
Since churn data is imbalanced:

- Applied **SMOTE (Synthetic Minority Oversampling Technique)**

This improved churn class learning.

---

### 4. Model Training
Algorithm used:

**XGBoost Classifier**

Why XGBoost?

- Excellent performance on tabular data
- Handles feature interactions well
- Robust and scalable
- Strong classification accuracy

---

### 5. Model Saving
Serialized artifacts:

- `churn_model.pkl`
- `scaler.pkl`
- `model_columns.pkl`

These are used directly in deployment.

---

## 💻 Dashboard Features

The Streamlit dashboard allows users to:

- Enter customer details
- Predict churn probability
- Get instant classification results
- Simulate retention analysis

---

## 📈 Business Insights

Model findings suggest higher churn probability among:

- Month-to-month contract users
- Fiber optic internet customers
- High monthly charge customers
- Low tenure customers

### Business Actions
Organizations can:

- Target risky customers early
- Offer retention discounts
- Improve customer engagement
- Reduce churn losses

---

## 🔮 Future Improvements

Planned enhancements:

- SHAP explainability
- FastAPI deployment
- Docker containerization
- Cloud deployment
- CI/CD pipeline
- Hyperparameter tuning
- User authentication dashboard

---

## 👨‍💻 Author

**Shubham Kumar**  
Backend Developer | Machine Learning Enthusiast | Founder

GitHub: https://github.com/SawarnShubham

---

## 📜 License

This project is for educational and portfolio purposes.