# Nonlinear Regression & Classification Analysis

## Overview
This project explores **model complexity, generalization, and the bias–variance tradeoff**
through two machine learning tasks:

1. **Nonlinear Regression** on a synthetic dataset  
2. **Binary Classification (Customer Churn)** using logistic regression

Multiple models and complexity levels are compared to understand how different design
choices affect performance and overfitting.

---

## Part 1: Nonlinear Regression

### Task
Model a noisy nonlinear function:

\[
y = \sin(5\pi x) + \epsilon
\]

using two approaches:
- **Polynomial Ridge Regression**
- **Radial Basis Function (RBF) Regression**

### Models Compared
- Polynomial Ridge Regression (degree = 9, varying λ)
- RBF Regression with different numbers of basis functions (k)

### Key Takeaways
- Regularization (λ) is essential to prevent overfitting in high-degree polynomials
- Too few RBFs underfit; too many overfit
- **Moderate complexity provides the best generalization**
- Both methods model nonlinearity via feature-space transformation

---

## Part 2: Customer Churn Classification

### Task
Predict whether a customer will:
- **Stay (0)**
- **Churn (1)**

using logistic regression models with increasing complexity.

### Models Compared
- Linear Logistic Regression
- Polynomial Logistic Regression (degrees 2, 5, 9)

### Evaluation Strategy
- Train / Validation / Test split
- Metrics:
  - Accuracy
  - Precision
  - Recall
  - ROC–AUC

### Key Findings
- Linear logistic regression generalizes best
- Higher-degree polynomial models overfit
- Perfect training performance ≠ good validation performance
- **Simplicity outperformed complex nonlinear alternatives**

---

## Tools & Libraries
- Python
- Jupyter Notebook
- NumPy
- pandas
- scikit-learn
- matplotlib

---

## Key Concepts Demonstrated
- Bias–variance tradeoff
- Overfitting vs. underfitting
- Regularization
- Feature-space transformations
- Model selection using validation data
- Proper evaluation practices

---

## Authors
- Khaled Abu Lebdeh  
- Aws Hammad  

