import os
import pandas as pd
from sklearn.model_selection import train_test_split

df_encoded = pd.read_csv('data/cleaned_data/clean_df.csv')

X = df_encoded.drop('loan_status', axis = 1)
y = df_encoded['loan_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0, stratify=y)

print(y_train.columns)
data_path = os.path.join("data","split_data")
os.makedirs(data_path)

X_test.to_csv(os.path.join(data_path,"X_test.csv"))
X_train.to_csv(os.path.join(data_path,"X_train.csv"))
y_test.to_csv(os.path.join(data_path,"y_test.csv"))
y_train.to_csv(os.path.join(data_path,"y_train.csv"))
