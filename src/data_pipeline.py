"""Leakage-free preparation for the cross-sectional Telco churn dataset."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = 'Churn'
ID = 'customerID'
NUMERIC = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']

def load_data(path):
    path = Path(path)
    df = pd.read_excel(path, engine='xlrd') if path.suffix.lower() == '.xls' else pd.read_csv(path)
    if TARGET not in df or ID not in df:
        raise ValueError('Training data must contain customerID and Churn')
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise ValueError('Customer identifiers must be unique and nonmissing')
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    if not df[TARGET].isin(['Yes','No']).all():
        raise ValueError('Churn must be Yes or No')
    return df

def split_data(df, seed=42):
    train_val, test = train_test_split(df, test_size=.20, random_state=seed, stratify=df[TARGET])
    train, val = train_test_split(train_val, test_size=.25, random_state=seed, stratify=train_val[TARGET])
    return train.copy(), val.copy(), test.copy()

def features(df):
    return df.drop(columns=[TARGET, ID], errors='ignore').copy()
