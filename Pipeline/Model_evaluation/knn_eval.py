import json
import pickle
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score

#Load test data
X_test = pd.read_csv('data/split_data/X_test.csv')
y_test = pd.read_csv('data/split_data/y_test.csv', usecols=['loan_status'])

#import svm model
KNN = pickle.load(open('knn_model.pkl','rb'))

#predict
KNN_pred = KNN.predict(X_test)

#evaluate performance
accuracy = accuracy_score(y_test, KNN_pred)
precision = precision_score(y_test, KNN_pred)
recall = recall_score(y_test, KNN_pred)


KNN_metrics_dict={
    'accuracy':accuracy,
    'precision':precision,
    'recall':recall
}

with open('KNN_metrics.json', 'w') as file:
    json.dump(KNN_metrics_dict, file, indent=4)