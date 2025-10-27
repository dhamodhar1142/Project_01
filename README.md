# Patient Risk Prediction Model (Diabetes)

## Project Description
This project implements a machine learning model to predict diabetes risk in patients using the Pima Indians Diabetes Database. The model uses various health indicators such as glucose levels, BMI, age, and other medical factors to classify patients as diabetic or non-diabetic.

## Dataset
The project uses the Pima Indians Diabetes Database, which contains 768 records of female patients with 8 medical predictor variables:
- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI (Body Mass Index)
- Diabetes Pedigree Function
- Age

## Model
The project implements a Logistic Regression classifier to predict diabetes. The model is trained on 80% of the data and tested on the remaining 20%.

## Results
The model achieves:
- **Accuracy**: 79%
- **ROC AUC Score**: 0.84

Detailed classification metrics are available in the `results.txt` file.

## Instructions

### Prerequisites
- Python 3.x
- Required libraries: pandas, numpy, scikit-learn

### Installation
```bash
pip install pandas numpy scikit-learn
```

### Running the Model
```bash
python patient_risk_prediction.py
```

## Output
The model generates:
1. Classification report with precision, recall, and F1-scores
2. Overall accuracy score
3. ROC AUC score

## Author
Dhamodhar Reddy Atla
