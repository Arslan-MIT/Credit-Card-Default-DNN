# 💳 Credit Card Default Prediction Using Deep Neural Networks

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-FinTech%20%2F%20Risk%20Modeling-blueviolet)
![Type](https://img.shields.io/badge/Type-Academic%20Project-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

> A PyTorch implementation of deep neural networks for binary classification of credit card default risk, with thorough preprocessing, class imbalance handling, and model interpretability analysis.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results & Analysis](#-results--analysis)
- [Key Findings](#-key-findings)
- [Technologies](#-technologies)
- [Report](#-report)
- [License](#-license)

---

## 🔍 Overview

Credit card default prediction is a critical problem in financial risk management. This project implements and evaluates **Deep Neural Networks (DNNs)** in PyTorch to predict whether a credit card holder will default on their next payment, based on demographic data, credit history, and payment behavior.

The project covers the full ML pipeline: data preprocessing → class imbalance handling → model design → hyperparameter tuning → evaluation → interpretability.

---

## ❓ Problem Statement

Given historical credit card data including:
- **Demographics**: age, gender, education, marital status
- **Credit info**: credit limit, bill statements (6 months)
- **Payment history**: repayment status, payment amounts

**Predict**: Whether the customer will **default** (1) or **not default** (0) next month.

This is a **binary classification** task with significant **class imbalance** (default cases are the minority class).

---

## 📊 Dataset

| Attribute | Detail |
|---|---|
| Source | UCI Machine Learning Repository — Default of Credit Card Clients |
| Samples | 30,000 records |
| Features | 23 input features |
| Target | Binary: default next month (0/1) |
| Imbalance | ~78% non-default, ~22% default |

**Preprocessing steps applied:**
- Missing value analysis and imputation
- Label encoding for categorical variables
- StandardScaler normalization
- SMOTE / class-weighted loss for imbalance
- Train/Validation/Test split: 70/15/15

---

## 🏗️ Model Architecture

```
Input Layer       →  23 features
Dense Layer 1     →  256 neurons, ReLU, BatchNorm, Dropout(0.3)
Dense Layer 2     →  128 neurons, ReLU, BatchNorm, Dropout(0.3)
Dense Layer 3     →  64 neurons,  ReLU, BatchNorm, Dropout(0.2)
Dense Layer 4     →  32 neurons,  ReLU
Output Layer      →  1 neuron, Sigmoid (binary classification)
```

**Training configuration:**
| Hyperparameter | Value |
|---|---|
| Loss Function | Binary Cross-Entropy (weighted) |
| Optimizer | Adam |
| Learning Rate | 1e-3 with ReduceLROnPlateau |
| Batch Size | 64 |
| Epochs | 100 (early stopping) |
| Regularization | L2 weight decay + Dropout |

---

## 📂 Project Structure

```
📦 credit-card-default-dnn/
├── 📄 README.md
├── 📓 report.pdf                        # Full academic report
├── 🐍 src/
│   ├── data_preprocessing.py            # Cleaning, encoding, scaling, SMOTE
│   ├── model.py                         # DNN architecture definition
│   ├── train.py                         # Training loop with early stopping
│   ├── evaluate.py                      # Metrics, confusion matrix, ROC curve
│   └── utils/
│       ├── visualize.py                 # Training curves, feature importance
│       └── config.py                    # Hyperparameter configuration
├── 📊 results/
│   ├── metrics/                         # Logs: accuracy, F1, AUC per epoch
│   └── plots/                           # ROC curves, confusion matrices
└── 📋 requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Arslan-MIT/credit-card-default-dnn.git
cd credit-card-default-dnn

python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

---

## 🚀 Usage

### Preprocess Data
```bash
python src/data_preprocessing.py --input ./data/credit_card.csv --output ./data/processed/
```

### Train Model
```bash
python src/train.py --epochs 100 --lr 0.001 --batch_size 64 --weighted_loss True
```

### Evaluate Model
```bash
python src/evaluate.py --model_path ./checkpoints/best_model.pth --test_data ./data/processed/test.csv
```

### Plot Results
```bash
python src/utils/visualize.py --mode all --results_dir ./results/
```

---

## 📊 Results & Analysis

| Metric | Value |
|---|---|
| Accuracy | ~XX% |
| Precision | ~XX% |
| Recall | ~XX% |
| F1 Score | ~0.XX |
| AUC-ROC | ~0.XX |

> 📌 Complete evaluation tables, ROC curves, and confusion matrices are available in `report.pdf`.

---

## 💡 Key Findings

- ✅ **Weighted Binary Cross-Entropy** outperformed SMOTE oversampling for handling class imbalance
- ✅ **BatchNorm + Dropout** combination was essential to prevent overfitting on the tabular dataset
- ✅ **Payment history features** (PAY_0 through PAY_6) were the most predictive features
- ✅ Deeper architectures (4+ layers) did not yield significant gains over the 3-layer baseline — simpler DNNs generalized better
- ✅ **AUC-ROC** was a more informative metric than accuracy given the class imbalance

---

## 🛠️ Technologies

| Tool | Purpose |
|---|---|
| **PyTorch** | Model definition & training |
| **scikit-learn** | Preprocessing, metrics, SMOTE |
| **imbalanced-learn** | SMOTE implementation |
| **Pandas / NumPy** | Data manipulation |
| **Matplotlib / Seaborn** | Visualization |

---

## 📄 Report

The full academic report (`report.pdf`) covers:
- Motivation and financial domain context
- Feature engineering and preprocessing decisions
- Architecture design and ablation studies
- Full experimental results with discussion
- Comparison with traditional ML baselines (Logistic Regression, Random Forest)

---

## 📜 License

This project is intended for **academic and educational use only**.  
© 2025 Muhammad Arslan — MS Artificial Intelligence, University of Management and Technology, Lahore.  
Redistribution or commercial use without explicit permission is not permitted.
