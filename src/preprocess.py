import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib

def load_data(path="data/student_data.csv"):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    # Fill missing numeric values
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    return df

def encode_data(df):
    encoders = {}
    for col in ["gender", "program_interest"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    joblib.dump(encoders, "model/encoders.joblib")
    return df

def prepare_data(path="data/student_data.csv"):
    df = load_data(path)
    df = clean_data(df)
    df = encode_data(df)
    return df

if __name__ == "__main__":
    df = prepare_data()
    print(df.head())
