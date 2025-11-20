import os
import pandas as pd


file_path = 'data/load_data/load_df.csv'
df = pd.read_csv(file_path)

df.info(),
df.dtypes
df.shape
df.isnull().sum()

data_path = os.path.join("data","info_data")
os.makedirs(data_path)
df.to_csv(os.path.join(data_path,"info_df.csv"))



"""
with open('metrics.json', 'w') as file:
    json.dump(metrics_dict, file, indent=4)"""