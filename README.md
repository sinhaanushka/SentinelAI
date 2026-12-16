# 🏭 SentinelAI – AI-Powered Predictive Maintenance and Early Failure Warning System (Prediction of System Failures-Tier 2/INTERMEDIATE)

**Predict machine failure risks before breakdowns using Machine Learning.**

SentinelAI is an AI-powered predictive maintenance system that analyses industrial machine sensor readings to identify potential failure risks and unusual operating patterns. It helps maintenance teams detect warning signs early and make informed maintenance decisions.

---

## 🚀 Live Demo

Try SentinelAI here: https://sentinelai-prediction-of-system-failure.streamlit.app/


## 🚨 Problem Statement

Unexpected machine breakdowns in industrial environments can lead to production delays, equipment damage, increased maintenance costs, and operational disruptions.

Traditional maintenance approaches often depend on fixed schedules or repairing equipment after failure. These approaches may not identify potential problems early enough.

There is a need for an intelligent system that can analyse machine sensor data, identify potential failure risks, and support timely maintenance decisions.

## 💡 Our Solution

SentinelAI uses Machine Learning algorithms to analyse machine sensor readings and predict potential failure risks.

The system provides:

- **Machine Failure Prediction:** Predicts whether a machine is likely to experience failure based on its sensor readings.
- **Failure Risk Assessment:** Categorises the model's failure score into Low, Medium, or High risk.
- **Anomaly Detection:** Identifies unusual sensor patterns using Isolation Forest.
- **Maintenance Recommendations:** Provides rule-based suggestions based on sensor readings.
- **Feature Importance:** Shows which sensor features influence the model's predictions.

## 🎯 Project Objectives

1. Identify potential machine failure risks using sensor data.
2. Detect unusual machine operating patterns.
3. Provide early warning signals for maintenance inspection.
4. Help maintenance teams prioritise machines for inspection.
5. Demonstrate how AI and Machine Learning can support predictive maintenance.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly |
| Web Framework | Streamlit |
| Model Storage | Joblib |
| Development Environment | Google Colab, VS Code |
| Version Control | Git, GitHub |

## 📊 Dataset

**Dataset_System_failure (AI4I 2020 Predictive Maintenance Dataset)**

Source: UCI Machine Learning Repository

Dataset Link: https://archive.ics.uci.edu/dataset/601/ai4i

The dataset contains 10,000 observations of industrial machine operating conditions.

### Input Features

SentinelAI uses six sensor features:

- Machine Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

### Target Variable

- `Machine failure` – Indicates whether a machine failure occurred (0 = No Failure, 1 = Failure).

**Note:** The AI4I 2020 dataset is synthetic. The project is a prototype and should be evaluated further using real industrial sensor data before real-world deployment.

## 🤖 Machine Learning Models

SentinelAI uses the following models:

### 1. Logistic Regression
Used as a baseline classification model for predicting machine failure.

### 2. Random Forest Classifier
Used as the primary machine failure prediction model. It combines multiple decision trees to classify potential machine failures.

### 3. Isolation Forest
Used for anomaly detection to identify unusual sensor patterns that may require inspection.

### Additional Techniques

- Data preprocessing
- Feature scaling
- One-hot encoding
- Class imbalance handling using class weights
- Model evaluation using Precision, Recall, F1-score, and PR-AUC
- Permutation Feature Importance

## ⚙️ How SentinelAI Works

1. **Sensor Input:** The user enters machine operating conditions.
2. **Data Processing:** Input data is processed using the trained preprocessing pipeline.
3. **Failure Prediction:** The Random Forest model predicts the machine's failure class and produces a failure score.
4. **Risk Assessment:** The score is assigned a Low, Medium, or High risk category.
5. **Anomaly Detection:** Isolation Forest checks whether the sensor readings follow unusual patterns.
6. **Maintenance Recommendations:** The system generates rule-based maintenance suggestions.
7. **Visualization:** Results are displayed through an interactive Streamlit dashboard.

## 📸 Dashboard Preview

<!-- Add your dashboard screenshots in the screenshots folder and update these image paths. -->

### Machine Sensor Input
![Machine Sensor Input](screenshots/sensor-input.png)

### Machine Health Analysis
![Machine Health Analysis](screenshots/machine-health-analysis.png)

### Maintenance Recommendations
![Maintenance Recommendations](screenshots/maintenance-recommendations.png)

## 💻 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/sinhaanushka/SentinelAI.git
```

### Step 2: Navigate to the Project Folder

```bash
cd SentinelAI
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

### Step 5: Open the Dashboard

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

### Required Project Files

Make sure the following files are present in the project folder:

```text
SentinelAI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── sentinelai_rf_model.pkl
├── sentinelai_lr_model.pkl
├── sentinelai_isolation_model.pkl
├── sentinelai_limits.pkl
│
├── feature_importance.csv
│
└── screenshots/
    ├── sensor-input.png
    ├── machine-health-analysis.png
    └── maintenance-recommendations.png
```

The trained model files and feature importance file are required to run the dashboard.

## 👥 Team Members

| Team Member | GitHub Profile |
|---|---|
| Anushka Sinha | [GitHub Profile URL] |
| Srijoyee Ghosh | [GitHub Profile URL] |
| Madhumanti Deb | [GitHub Profile URL] |

## 🔮 Future Scope

- Integration with real-time industrial IoT sensor data.
- Real-time machine health monitoring.
- Improved model calibration and failure risk assessment.
- Advanced explainable AI techniques such as SHAP.
- Maintenance alerts and notification systems.
- Deployment for real industrial environments after proper validation.

## ⚠️ Disclaimer

SentinelAI is a hackathon prototype developed for educational and demonstration purposes. Its predictions and recommendations are decision-support signals, not guarantees of machine failure or safety assessments. They should not replace professional machine inspection or established maintenance procedures.

## 📄 Dataset Reference

AI4I 2020 Predictive Maintenance Dataset. (2020). UCI Machine Learning Repository.

DOI: https://doi.org/10.24432/C5HS5C

---

**Built with ❤️ by Team Syntax Overloaded**
