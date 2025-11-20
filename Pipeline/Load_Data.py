import os
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter

#set file path
file_path = 'loan_approval_dataset.csv'

# Load the latest version
df = kagglehub.dataset_load(
  KaggleDatasetAdapter.PANDAS,
  "architsharma01/loan-approval-prediction-dataset",
  file_path,
  # Provide any additional arguments like
  # sql_query or pandas_kwargs. See the
  # documenation for more information:
  # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
)




data_path = os.path.join("data","load_data")
os.makedirs(data_path)
df.to_csv(os.path.join(data_path,"load_df.csv"))