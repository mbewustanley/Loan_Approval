import pickle
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

#Load split data
X_train = pd.read_csv('data/split_data/X_train.csv')
y_train = pd.read_csv('data/split_data/y_train.csv', usecols=['loan_status'])


#fit model to training data
KNN = KNeighborsClassifier(n_neighbors = 2)
KNN.fit(X_train, y_train)

# save
pickle.dump(KNN, open('knn_model.pkl','wb'))