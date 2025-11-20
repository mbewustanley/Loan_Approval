import pickle
import pandas as pd
from sklearn.svm import SVC

#Load split data
X_train = pd.read_csv('data/split_data/X_train.csv',)
y_train = pd.read_csv('data/split_data/y_train.csv', usecols=['loan_status'])


# Define and train SVM
SVM = SVC(kernel = 'rbf', random_state = 0)
SVM.fit(X_train, y_train)

# save
pickle.dump(SVM, open('svm_model.pkl','wb'))