# Loan Default Risk Prediction Using Machine Learning

## Problem Statement

Loan applicants must be assessed by financial organizations to determine if they are likely to repay a loan or miss payments. Rejecting creditworthy applicants may limit lending opportunities, while approving loans for high-risk customers may cause financial losses. By seeing trends in previous financial data, machine learning models, like Logistic Regression, Random Forest, and SVM can help with this decision-making process.

The objective of this project is to build a predictive model that is able to classify loan applicants into two categories:

- **Low Risk (0): Likely to repay the loan**
- **High Risk (1): Likely to default on the loan**

Using the German Credit dataset from the UCI Machine Learning Repository, the machine learning models mentioned above were implemented and evaluated to determine which model performs best at identifying risky borrowers.

---

## Dataset

The dataset used in this project is the **German Credit dataset** from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

This dataset contains 1,000 loan applicants and 20 attributes, including:

- Credit history
- Loan duration
- Credit amount
- Employment status
- Savings account status
- Age
- Housing status

A problem I had realized right off the bat was that this dataset originally labels its credit outcomes as:

- **1 = Good Credit**
- **2 = Bad Credit**

However, for this project, I had to convert these labels into:

- **0 = Low Risk (likely to repay)**
- **1 = High Risk (likely to default)**

This proved challenging at first, but with the help of a few Google searches, I found the right method in being able to do this, and I was officially able to move onto the data preprocessing.

---

## Data Preprocessing

Before even thinking of training the machine learning models, several preprocessing steps were required to ensure the dataset could be properly analyzed.

First, the dataset was loaded from the `german.data` file. There were many choices of files to choose from for this dataset but I chose this one because it preserves the categorical attributes required for encoding. Next, the dataset had to be inspected for duplicates and for them to be removed, along with handling any missing values. The duplicates were easily dropped with no problems and the dataset was confirmed to have had no missing values after handling them. It should also be noted that after each step, the results were printed to make sure everything was done without issue.

Further, because many variables were categorical, label encoding was applied to convert the categorical values into numeric values that can be processed.

Additionally, scaling was applied to numerical variables using standardization. This step ensures that features with larger numerical ranges do not disproportionately influence the model.

After preprocessing, the dataset was divided into:

- **Feature matrix (X)** containing the predictor variables
- **Target vector (y)** containing the loan risk classification

---

## Train-Test Split

To evaluate model performance, the dataset was divided into training and testing sets using an 80/20 split. An 80/20 split means:

- **Training data:** 800 observations  
- **Testing data:** 200 observations

Stratified sampling was used to maintain the same proportion of high-risk and low-risk borrowers in both datasets. This is because when testing how many low-risk vs. high-risk applicants there were, the dataset showed a relative imbalance, containing approximately:

- **700 low-risk borrowers**
- **300 high-risk borrowers**

Even though there was an imbalance, maintaining this ratio during the train-test split helps ensure the fair evaluation of model performance between all 3 that will be used.

---

## Models Implemented

Finally, 3 machine learning classification models were trained and evaluated:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)


---

## Results

After training the models with the dataset, predictions were made, along with an accuracy for each model, a confusion matrix, and a classification report.

### Overall Accuracy

| Model | Accuracy |
|------|------|
| Logistic Regression | 0.765 |
| Random Forest | 0.770 |
| Support Vector Machine | 0.760 |

Random Forest achieved the **highest overall accuracy**, correctly classifying approximately 77% of loan applicants.

---

### High-Risk Detection (Recall)

I mention this specific high-risk recall that was detected because of the contradiction made between the highest recall here and the highest accuracy shown above.

| Model | Recall (High Risk) |
|------|------|
| Logistic Regression | 0.53 |
| Random Forest | 0.42 |
| Support Vector Machine | 0.45 |

Although Random Forest achieved the highest accuracy, according to this data, Logistic Regression performed better at identifying high-risk borrowers, correctly detecting approximately 53% of potential loan defaults. I found this incredibly interesting when reviewing my results, which will be explained more in-depth within the next section.

---

## Accuracy vs Recall

An interesting contradiction emerges when comparing overall accuracy with recall for the high-risk class. First, Random Forest achieved the highest accuracy, but it performed worse at identifying high-risk borrowers. On the other hand, Logistic Regression, while slightly less accurate overall, detected more of the borrowers who were likely to default.

After some research, I found out this can occur because the dataset contains more low-risk borrowers than high-risk borrowers (referring to the imbalance in the dataset mentioned prior). As a result, a model can achieve high overall accuracy by correctly predicting low-risk cases, while still missing many high-risk borrowers.

I find this an important lesson through this project, because this demonstrates why accuracy alone may not always be the best metric for evaluating models in financial risk problems.

---

## Conclusion

Using the German Credit dataset, this research investigated the application of machine learning models to predict loan default risk. As can be seen, SVM, Random Forest, and Logistic Regression models were used and assessed. Overall, all 3 models achieved similar accuracy levels, around 76–77%. However, Logistic Regression proved to be the most accurate when identifying high-risk borrowers, making it potentially more valuable in a financial risk context.

From a financial standpoint, finding high-risk customers is crucial since banks may suffer detrimental losses if they approve loans for people who are likely to default. Therefore, even if a model that overlooks high-risk loans might seem correct overall, it won't shield the institution from danger. 

To conclude, Logistic Regression may be the most useful and realistic model to use in a real-world sitaution because it was able to identify a bigger percentage of the high-risk borrowers, even if Random Forest was able to attain a slightly higher accuracy.