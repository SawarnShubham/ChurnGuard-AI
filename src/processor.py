import pandas as pd
def process_categorical_data(df):
    # Fix redundant labels
    cols_to_fix = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
                   'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in cols_to_fix:
        df[col] = df[col].replace({'No internet service': 'No', 'No phone service': 'No'})
    
    # Binary Mapping
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'MultipleLines', 
                   'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                   'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
    
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
    
    # One-Hot Encoding
    multi_cols = ['InternetService', 'Contract', 'PaymentMethod']
    df = pd.get_dummies(data=df, columns=multi_cols, drop_first=True)
    return df.astype(int)