# Pre-Training Dataset Risk Analyzer for Machine Learning

## 📌 Project Overview

This project builds a **machine learning system that analyzes a dataset before training and predicts potential risks such as:**

* Overfitting risk
* Underfitting risk
* Safe dataset behavior

The goal is to help data scientists **understand dataset quality before expensive model training** by studying dataset characteristics and past model behavior.

---

## 🚀 Motivation

In many ML pipelines, issues like **overfitting, underfitting, and noisy data are discovered only after training models**.
This project proposes a **pre-training risk analysis system** that evaluates dataset properties and predicts possible training problems in advance.

---

## 🧠 System Workflow

Dataset → Meta Feature Extraction → Baseline Model Evaluation → Risk Labeling → Meta-Model Training → Risk Prediction

Steps performed:

1. Extract dataset meta-features
2. Train baseline ML models
3. Measure training vs testing accuracy gap
4. Assign dataset risk label
5. Train a meta-model to predict dataset risk
6. Predict risk for new unseen datasets

---

## 📊 Meta Features Used

The system analyzes statistical properties of datasets including:

* Number of samples
* Number of features
* Feature-to-sample ratio
* Average feature variance
* Feature correlation
* Class imbalance ratio
* Missing value percentage

These properties help estimate how the dataset might behave during training.

---

## 🏗 Project Structure

```
dataset_risk_analyzer/
│
├── data/
│   ├── iris.csv
│   ├── breast_cancer.csv
│   ├── wine.csv
│   └── digits.csv
│
├── meta_features.py
├── baseline_model.py
├── risk_label.py
├── meta_dataset_builder.py
├── meta_model.py
├── predictor.py
├── test_day5.py
│
├── meta_dataset.csv
├── meta_model.pkl
│
└── README.md
```

---

## ⚙️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit (optional UI)
* Git & GitHub

---

## 🧪 Datasets Used

The system was tested using several benchmark datasets:

* Iris Dataset
* Breast Cancer Dataset
* Wine Dataset
* Digits Dataset

These datasets were used to generate the **meta-dataset used to train the risk prediction model**.

---

## 🤖 Meta-Model

A **Random Forest Classifier** was trained on dataset meta-features to predict the risk category of new datasets.

Model Output Example:

```
Predicted Risk: Safe Dataset
```

---

## ▶️ How to Run the Project

1. Clone the repository

```
git clone https://github.com/yourusername/dataset-risk-analyzer.git
```

2. Install required libraries

```
pip install pandas numpy scikit-learn streamlit
```

3. Run prediction test

```
python test_day5.py
```

Optional UI:

```
streamlit run app.py
```

---

## 📈 Future Improvements

* Increase number of datasets for meta-training
* Add noise detection metrics
* Improve risk labeling strategy
* Add visualization dashboard
* Integrate with AutoML pipelines

---

## 🎓 Academic Value

This project demonstrates concepts from:

* Meta-Learning
* Dataset Complexity Analysis
* Automated Machine Learning (AutoML)
* Data Quality Assessment

It can be extended into a **research paper on pre-training dataset risk prediction**.

---

## 👩‍💻 Authors

Developed as a Machine Learning project by:

* Lakshya Rastogi
* Project Partner

---

## 📜 License

This project is for educational and research purposes.
