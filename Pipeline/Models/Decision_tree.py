import pickle
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

#Load split data
X_train = pd.read_csv('data/split_data/X_train.csv')
y_train = pd.read_csv('data/split_data/y_train.csv', usecols=['loan_status'])


#Define and train Decision tree
DTC = DecisionTreeClassifier(criterion = 'entropy', random_state = 0)
DTC.fit(X_train, y_train)


# save
pickle.dump(DTC, open('dtc_model.pkl','wb'))