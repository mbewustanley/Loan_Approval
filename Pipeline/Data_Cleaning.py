import os
import pandas as pd

df = pd.read_csv('data/info_data/info_df.csv')

#to clean the column names of whitespace
df.columns = df.columns.str.strip()
df.columns



# there are 3 categorical variables with 2 levels each.
# Both have the object dtype.
# i'll create a function to identify and convert them to the category dtype and return an encoded dataframe

def df_encode(df, category='object'):
  #identify the 'object' dtypes
  categorical_cols = df.select_dtypes(category).columns.tolist()

  #copy the dataset
  df_encoded = df.copy()

  #convert to 'category' dtype
  df_encoded[categorical_cols] = df_encoded[categorical_cols].astype('category')

  #encode with .cat.codes
  for column in df_encoded[categorical_cols]:
    df_encoded[column] = df_encoded[column].cat.codes
  df_encoded = df_encoded.astype('int64')

  return df_encoded

df_encoded = df_encode(df)
df_encoded.head()

df_encoded.info()

data_path = os.path.join("data","cleaned_data")
os.makedirs(data_path)
df_encoded.to_csv(os.path.join(data_path,"clean_df.csv"))

