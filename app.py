from src.data_loader import load_and_clean_raw_data
from src.processor import process_categorical_data
from src.model_trainer import train_and_save_model
import os

def main():
    # Paths definition
    RAW_DATA = 'data/raw/telco-customer-churn.csv'
    MODEL_DIR = 'models'
    
    print("🚀 Starting End-to-End Pipeline...")
    
    # Step 1: Load & Basic Clean
    if not os.path.exists(RAW_DATA):
        print(f"❌ Error: {RAW_DATA} not found!")
        return
        
    df_raw = load_and_clean_raw_data(RAW_DATA)
    print("✅ Data Loaded.")

    # Step 2: Processing & Encoding
    df_processed = process_categorical_data(df_raw)
    print("✅ Feature Engineering & Encoding Complete.")

    # Step 3: Train, Balance (SMOTE) & Save
    train_and_save_model(df_processed, MODEL_DIR)
    
    print("\n🎉 Pipeline Execution Successful! Your model is ready in /models.")

if __name__ == "__main__":
    main()