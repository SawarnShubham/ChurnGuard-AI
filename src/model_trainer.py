import joblib
import os
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

def train_and_save_model(df, model_dir='../models'):
    # 1. Features and Target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # 2. Train-Test Split (Maintaining Ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Handling Imbalance with SMOTE
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    
    # 4. Training Weighted XGBoost
    # Using the weight logic we perfected in the notebook
    weight = sum(y_train == 0) / sum(y_train == 1)
    model = XGBClassifier(
        n_estimators=100, 
        scale_pos_weight=weight, 
        learning_rate=0.05, 
        max_depth=4, 
        random_state=42
    )
    
    print("🚀 Training starting...")
    model.fit(X_train_res, y_train_res)
    
    # 5. Quick Validation
    y_pred = model.predict(X_test)
    print(f"✅ Training Complete. Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print(classification_report(y_test, y_pred))
    
    # 6. Save Assets
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    joblib.dump(model, os.path.join(model_dir, 'churn_model.pkl'))
    joblib.dump(list(X.columns), os.path.join(model_dir, 'model_columns.pkl'))
    
    print(f"💾 Model and Columns saved to {model_dir}")
    return model