#Importing all the libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

#Manually adding all the column names from the dataset
columns = [
    'Status_Checking',
    'Duration',
    'Credit_History',
    'Purpose',
    'Credit_Amount',
    'Savings',
    'Employment_Since',
    'Installment_Rate',
    'Personal_Status_Sex',
    'Other_Debtors',
    'Residence_Since',
    'Property',
    'Age',
    'Other_Installment_Plans',
    'Housing',
    'Existing_Credits',
    'Job',
    'Num_People_Liable',
    'Telephone',
    'Foreign_Worker',
    'Credit_Risk'
]

#Reading the dataset file, and using sep=' ' since the dataset is separated by spaces.
df = pd.read_csv("german.data", sep=' ', header=None, names=columns) 

#print(df.head())              Testing to make sure the dataset was successfully read

#Since this dataset uses 1 for low risk and 2 for high risk, I need to make the switch over to 0 and 1, respectively.
df['Target'] = np.where(df['Credit_Risk'] == 2, 1, 0)
df.drop('Credit_Risk', axis=1, inplace=True)


#STEP 1: DATA PREPROCESSING

#Dropping the duplicates
df = df.drop_duplicates()
#print("Duplicate rows:", df.duplicated().sum())          Testing to make sure all duplicates were successfully dropped

#Handling all the missing values
df = df.dropna()
#print(df.isnull().sum())          Checking for any missing values

#First, identifying categorial columns
cat_cols = df.select_dtypes(include=['object']).columns

#Then, encoding the columns
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

#First, identifying the numeric columns, excluding the target
num_cols = df.drop('Target', axis=1).select_dtypes(include=['int64','float64']).columns

#Then, applying the scaling
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

#Final check of Step 1: Data Preprocessing
#print(df.head())
#print(df.info())


#STEP 2: FEATURE AND LABEL DEFINITION

#Target variable - (df['Target'] was established prior to step 1)
y = df['Target']

#Dropping target from features 
X = df.drop('Target', axis=1)

#Final check of Step 2: Feature and label definition
#print(X.shape)           Should be (1000, 20) since X has 1000 rows, representing the applicants, and 20 columns, representing the features.
#print(y.shape)           Should be (1000,) since y just has the 1000 rows
#print(y.value_counts())       Just testing to see how many high risk vs. low risk applicants there are


#STEP 3: TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,  #Features
    y,  #Target
    test_size=0.2,  
    random_state=42, 
    stratify=y #Keeps balance in train-test since the test in line 89 shows a general imbalance between the low risk and high risk applicants
)

#Final check of Step 3: Train-test split
#print("X_train shape:", X_train.shape)                 Testing the new shape outputs
#print("X_test shape:", X_test.shape)    
#print("y_train distribution:\n", y_train.value_counts())             Testing the distribution between the low and high risk applicants
#print("y_test distribution:\n", y_test.value_counts())


#STEP 4: MODEL TRAINING

#Logistic Regression
log_reg = LogisticRegression(random_state=42, max_iter=1000) #Initializing the model (logistic regression)
log_reg.fit(X_train, y_train) #Training the model (logistic regression)
y_pred_log = log_reg.predict(X_test) #Prediction using logistic regression

#Random Forest
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42) #Initializing the model (random forest)
rf_clf.fit(X_train, y_train) #Training the model (random forest)
y_pred_rf = rf_clf.predict(X_test) #Finally, the prediction using random forest

#SVM
svm_clf = SVC(kernel='rbf', random_state=42) #Initializing the model (SVM)
svm_clf.fit(X_train, y_train) #Training the model (SVM)
y_pred_svm = svm_clf.predict(X_test) #Predicting using SVM



#STEP 5: EVALUATE

#Logistic Regression
print("======== Logistic Regression ========")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))
print("Classification Report:\n", classification_report(y_test, y_pred_log))

#Random Forest
print("========= Random Forest =========")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("Classification Report:\n", classification_report(y_test, y_pred_rf))

#SVM
print("========= Support Vector Machine ==========")
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))
print("Classification Report:\n", classification_report(y_test, y_pred_svm))


#STEP 6: MODEL COMPARISON
#Logistic Regression: 0.765 -> 76% accuracy
#Random Forest: 0.77 -> 77% accuracy
#SVM: 0.76 -> 76% accuracy

#Between all 3 models used, random forest is the most accurate, followed very closely by both 
#logistic regression and SMV. However, all 3 models average to have about the exact same accuracy.
#According to the recall for high-risk classification (1) for all the models, Logistic Regression
#gave the highest number, 0.53, while Random Forest and SVM gave 0.42 and 0.45, respectively. This
#means that Logistic Regression performs best for detecting high risk applicants, while Random Forest 
#has the worst recall for the minority class, even though its accuracy is slightly higher. I found this particularly
#interesting because this shows that accuracy alone can be misleading with imbalanced datasets — you 
#might have a high overall accuracy but still miss many high-risk applicants.


#STEP 7: CONCLUSION
#The goal of this predictive model is to help financial institutions determine whether a loan applicant is 
#likely to repay a loan (low risk) or default (high risk). Accurately identifying high-risk applicants is 
#important because loan defaults can lead to significant financial losses for banks. As can be seen through
#the output within the terminal and the conclusion, all 3 classifiers — Logistic Regression, Random Forest, 
#and SVM — achieved similar overall accuracy, meaning they correctly classified roughly three out of four 
#loan applicants. However, accuracy alone is not the most important metric in a financial risk context. 
#For banks, the more critical task is identifying applicants who are likely to default, since failing to 
#detect these borrowers can result in financial loss. From a financial risk perspective, Logistic Regression 
#may be the most useful model, because it detects a larger portion of risky borrowers. While Random Forest 
#correctly identifies more low-risk applicants, its lower recall for high-risk cases means more potentially 
#risky borrowers might still receive loans.