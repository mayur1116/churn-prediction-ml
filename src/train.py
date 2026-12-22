import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv('data/Telco-Customer-Churn.csv')
df.drop_duplicates(inplace=True)
df.drop(columns=['customerID'], inplace=True)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(df)

X = df.drop(columns=['Churn'])
y = df['Churn'].map({'Yes': 1, 'No': 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
cat_cols = [col for col in X.columns if col not in num_cols]

#Imputing Transformer
trf1 = ColumnTransformer([('impute', SimpleImputer(strategy='median'), num_cols), ('impute1', SimpleImputer(strategy='most_frequent'), cat_cols)], remainder='passthrough',verbose_feature_names_out=False).set_output(transform='pandas')

#Scaling Transformer
trf2 = ColumnTransformer([('scaling', StandardScaler(), num_cols)], remainder='passthrough',verbose_feature_names_out=False).set_output(transform='pandas')

#OHE Transformer
trf3 = ColumnTransformer([('encoding', OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore'),cat_cols)],remainder='passthrough',verbose_feature_names_out=False).set_output(transform='pandas')

#Model
trf4 = LogisticRegression()

pipe = Pipeline([
    ('trf1',trf1),
    ('trf2',trf2),
    ('trf3',trf3),
    ('trf4',trf4)
])

pipe.fit(X_train,y_train)
y_predict = pipe.predict(X_test)

print('Accuracy Score :\n',accuracy_score(y_test,y_predict))
print('Confusion Matrix :\n',confusion_matrix(y_test,y_predict))
print('Classification Report :\n', classification_report(y_test,y_predict))