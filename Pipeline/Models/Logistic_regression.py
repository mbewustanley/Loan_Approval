import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression

#Load split data
X_train = pd.read_csv('data/split_data/X_train.csv')
y_train = pd.read_csv('data/split_data/y_train.csv', usecols=['loan_status'])

#fit model to training data
LR = LogisticRegression(random_state = 0)
LR.fit(X_train, y_train)


# save
pickle.dump(LR, open('lr_model.pkl','wb'))