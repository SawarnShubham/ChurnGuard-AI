import pandas as pd

def load_and_clean_raw_data(filepath):
    df = pd.read_csv(filepath)
    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(subset=['TotalCharges'], inplace=True)
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
    return df