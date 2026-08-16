# Bank Marketing Classification Project

## a. Problem Statement

The objective of this project is to build a machine learning classification system that predicts whether a bank client will subscribe to a term deposit based on their demographic information, financial status, and previous interaction history with the bank's marketing campaigns. This prediction helps the bank optimize their marketing efforts by identifying potential customers who are more likely to respond positively to term deposit offers, thereby improving campaign efficiency and reducing marketing costs.

The project implements and compares five different classification algorithms to determine the most effective model for this binary classification task, evaluating each model using comprehensive performance metrics including Accuracy, AUC Score, Precision, Recall, F1 Score, and Matthews Correlation Coefficient (MCC).

## b. Dataset Description

The dataset contains data from direct marketing campaigns of a Portuguese banking institution. The marketing campaigns were based on phone calls, and often the same client was contacted multiple times.

### Dataset Size
- **Total Records**: 45,211
- **Features**: 16 input variables + 1 target variable
- **File**: Bank-Data.csv

### Features

#### Bank Client Data
1. **age** (numeric): Age of the client
2. **job** (categorical): Type of job
   - Values: "admin.", "unknown", "unemployed", "management", "housemaid", "entrepreneur", "student", "blue-collar", "self-employed", "retired", "technician", "services"
3. **marital** (categorical): Marital status
   - Values: "married", "divorced", "single" (note: "divorced" means divorced or widowed)
4. **education** (categorical): Education level
   - Values: "unknown", "secondary", "primary", "tertiary"
5. **default** (binary): Has credit in default?
   - Values: "yes", "no"
6. **balance** (numeric): Average yearly balance, in euros
7. **housing** (binary): Has housing loan?
   - Values: "yes", "no"
8. **loan** (binary): Has personal loan?
   - Values: "yes", "no"

#### Last Contact of Current Campaign
9. **contact** (categorical): Contact communication type
   - Values: "unknown", "telephone", "cellular"
10. **day** (numeric): Last contact day of the month
11. **month** (categorical): Last contact month of year
    - Values: "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
12. **duration** (numeric): Last contact duration, in seconds

#### Other Attributes
13. **campaign** (numeric): Number of contacts performed during this campaign for this client (includes last contact)
14. **pdays** (numeric): Number of days that passed by after the client was last contacted from a previous campaign
    - -1 means client was not previously contacted
15. **previous** (numeric): Number of contacts performed before this campaign for this client
16. **poutcome** (categorical): Outcome of the previous marketing campaign
    - Values: "unknown", "other", "failure", "success"

#### Target Variable
17. **y** (binary): Has the client subscribed a term deposit?
    - Values: "yes", "no"

## c. GitHub Repository Link

**GitHub Repository**: https://github.com/2025ac05882/Machine_Learning_Assignment_02

The repository contains all required files including:
- Dataset (Bank-Data.csv)
- ML models implementation (ml_models.py and ml_models.ipynb)
- Streamlit web application (app.py and app.ipynb)
- Requirements file (requirements.txt)
- Documentation (README.md)
- Model comparison results (model_results.csv)

## d. Models Used

### Model Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---------------|----------|-----|-----------|--------|-----|-----|
| Logistic Regression | 0.8861 | 0.7436 | 0.6148 | 0.0709 | 0.1271 | 0.1811 |
| Decision Tree | 0.8425 | 0.6341 | 0.3383 | 0.3620 | 0.3498 | 0.2605 |
| KNN | 0.8841 | 0.6854 | 0.5124 | 0.1947 | 0.2822 | 0.2654 |
| Naive Bayes | 0.8240 | 0.7249 | 0.2737 | 0.3053 | 0.2887 | 0.1889 |
| Random Forest | 0.8973 | 0.8211 | 0.6848 | 0.2259 | 0.3397 | 0.3540 |

### Model Performance Observations

| ML Model Name | Observation about model performance |
|---------------|------------------------------------|
| Logistic Regression | Achieved high accuracy (0.8861) and the highest precision (0.6148) among all models, indicating it's very good at identifying true positives when it predicts positive. However, it has very low recall (0.0709), meaning it misses many actual positive cases. This suggests the model is conservative in predicting positive outcomes, prioritizing precision over recall. |
| Decision Tree | Showed moderate accuracy (0.8425) but achieved the highest recall (0.3620) among all models, meaning it's better at capturing actual positive cases. It has balanced precision and recall, resulting in a good F1 score (0.3498). The model is interpretable and provides insights into decision boundaries, though it may be prone to overfitting. |
| KNN | Demonstrated good accuracy (0.8841) with balanced performance across most metrics. It achieved moderate precision (0.5124) and recall (0.1947), resulting in a reasonable F1 score (0.2822). The model's performance suggests it captures some patterns in the data but may be sensitive to the choice of K value and feature scaling. |
| Naive Bayes | Had the lowest accuracy (0.8240) among all models but showed competitive AUC score (0.7249), indicating reasonable discrimination ability. It achieved balanced precision (0.2737) and recall (0.3053), suggesting it treats both classes more evenly. The model's simplicity and fast training make it suitable for baseline comparisons. |
| Random Forest | Achieved the best overall performance with highest accuracy (0.8973), AUC score (0.8211), and MCC score (0.3540). It combines high precision (0.6848) with moderate recall (0.2259), resulting in a strong F1 score (0.3397). The ensemble approach effectively handles the dataset complexity and provides robust predictions with good generalization. |


```
