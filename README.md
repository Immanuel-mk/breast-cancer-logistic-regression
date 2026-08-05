# Breast Cancer Classification using Logistic Regression

## Project Overview

This project applies **Logistic Regression** to the Breast Cancer Wisconsin Diagnostic dataset to classify tumors as **benign or malignant**.

The project was developed as a hands-on machine learning exercise to understand the complete workflow of a binary classification problem, from exploratory data analysis and preprocessing through model training, evaluation, and interpretation.

## Objective

The objective is to build a Logistic Regression model that can classify breast tumors based on numerical characteristics extracted from digitized images of breast tissue.

The project focuses not only on achieving good classification performance, but also on understanding how Logistic Regression makes predictions and how its performance can be evaluated.

## Dataset

The project uses the **Breast Cancer Wisconsin Diagnostic dataset** provided through `scikit-learn`.

The dataset contains numerical features describing characteristics of cell nuclei, including measurements such as:

* Mean radius
* Mean texture
* Mean perimeter
* Mean area
* Mean smoothness
* Mean concavity
* Mean concave points
* And additional related measurements

The target variable represents the tumor classification.

In the dataset:

* `0` represents **Malignant**
* `1` represents **Benign**

A separate `diagnosis` column was created during exploratory analysis to make the class labels easier to interpret visually.

## Exploratory Data Analysis

The project performs several exploratory analyses before model training, including:

* Dataset shape and descriptive statistics
* Null-value inspection
* Class distribution analysis
* Feature distributions
* Histograms with diagnosis-based comparisons
* Boxplot analysis
* Feature correlation analysis
* Identification of highly correlated features
* Correlation between individual features and the target
* Comparison of feature means between diagnosis classes

The analysis particularly examines features such as:

* Mean radius
* Mean texture
* Mean perimeter
* Mean area
* Mean smoothness
* Mean concavity
* Mean concave points

## Data Preprocessing

The target variable and exploratory `diagnosis` label are separated from the predictor variables before model training.

The dataset is divided into training and testing sets using an **80/20 split**.

Stratified sampling is used to preserve the class distribution between the training and testing sets.

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The predictor variables are then standardized using `StandardScaler`.

The scaler is fitted only on the training data and subsequently applied to both the training and test sets.

## Model

The machine learning algorithm used is **Logistic Regression**.

The model is trained using the standardized training features:

```python
model = LogisticRegression()
model.fit(X_train_scaled, y_train)
```

The project also examines the learned model coefficients to understand how individual features contribute to the model's decision function.

## Predictions

The trained model is used to generate:

* Class predictions
* Prediction probabilities
* Decision-function scores

This provides insight into both the final classification and the model's confidence/probabilistic output.

## Model Evaluation

The model is evaluated using several classification metrics:

### Accuracy

Measures the proportion of predictions that are classified correctly.

### Precision

Measures the proportion of predicted positive cases that are actually positive.

### Recall

Measures the proportion of actual positive cases that are correctly identified.

### F1 Score

Provides a combined measure of precision and recall.

### Confusion Matrix

The confusion matrix obtained from the test set was:

```text
[[41  1]
 [ 1 71]]
```

The matrix provides a breakdown of correct and incorrect predictions for the two classes.

### Classification Report

A classification report is also generated to provide class-level precision, recall, F1-score, and support.

## ROC Curve and ROC-AUC

The project also evaluates the model using a **Receiver Operating Characteristic (ROC) curve**.

The ROC curve examines the relationship between:

* False Positive Rate (FPR)
* True Positive Rate (TPR)

The **ROC-AUC score** is calculated to provide an additional measure of the model's ability to distinguish between the two classes across different classification thresholds.

## Key Learning Outcomes

Through this project, I gained practical experience with:

* Binary classification
* Exploratory Data Analysis
* Class distribution analysis
* Feature distributions
* Correlation analysis
* Train/test splitting
* Stratified sampling
* Feature standardization
* Logistic Regression
* Model coefficients
* Prediction probabilities
* Decision-function scores
* Confusion matrices
* Accuracy, precision, recall, and F1-score
* ROC curves
* ROC-AUC evaluation
* Interpreting classification results

## Technologies

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Google Colab
* Jupyter Notebook

## Repository Contents

```text
breast-cancer-logistic-regression/
│
├── README.md
├── Breast_Cancer_Logistic_Regression.ipynb
├── requirements.txt
└── .gitignore
```

## Conclusion

This project demonstrates an end-to-end introductory classification workflow using Logistic Regression.

The model achieved strong classification performance on the test data, while the additional confusion matrix, classification metrics, ROC curve, and ROC-AUC analysis provide multiple perspectives for evaluating the classifier.

The project also demonstrates an important machine learning principle: model evaluation should not rely on a single metric. Accuracy, precision, recall, F1-score, confusion-matrix analysis, and ROC-AUC can provide complementary information about classifier performance.
