import os
import glob
import numpy as np
import pandas as pd
import kagglehub
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# 1. FETCH AND LOAD THE DOWNLOADED KAGGLE DATASET
print("Downloading / verifying dataset from Kaggle...")
path = kagglehub.dataset_download("muhammadshahidazeem/customer-churn-dataset")

# Locate the CSV file inside the downloaded path
csv_files = glob.glob(os.path.join(path, "*.csv"))
if not csv_files:
    raise FileNotFoundError("Could not find any CSV files in the downloaded Kaggle path.")

csv_path = csv_files[0]
print(f"Loading data from: {csv_path}\n")
df = pd.read_csv(csv_path)

# 2. FILTER TO YOUR SPECIFIED COLUMNS + THE TARGET LABEL (Gender removed)
selected_features = ["Age", "Usage Frequency", "Payment Delay", "Subscription Type"]
target_column = "Churn"

# Verify all requested columns exist in your dataset
all_required_cols = selected_features + [target_column]
missing_cols = [col for col in all_required_cols if col not in df.columns]
if missing_cols:
    raise KeyError(f"The following columns were not found in the dataset: {missing_cols}")

# Filter the dataframe
df = df[all_required_cols]
print(f"Dataset filtered successfully! Current shape: {df.shape[0]} rows x {df.shape[1]} columns.\n")

# 3. ENCODE CATEGORICAL TEXT COLUMNS
# ==========================================
# Initialize label encoder using the exact space-separated column name
label_encoders = {}
le = LabelEncoder()

# FIXED: Changed "Subscription_Type" to "Subscription Type" to prevent KeyError
df["Subscription_Type_Encoded"] = le.fit_transform(df["Subscription Type"].astype(str))
label_encoders["Subscription Type"] = le

# Separate into features (X) and label target (y)
X = df[["Age", "Usage Frequency", "Payment Delay", "Subscription_Type_Encoded"]]
y = df[target_column]


# 4. SPLIT DATA AND TRAIN RANDOM FOREST MODEL
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training the Random Forest model on your 4 selected features...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate performance baseline
y_pred = model.predict(X_test)
print(f"Model Training Complete! Testing Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")

# 5. USER INTERACTIVE INPUT TESTING SECTION
print("="*40)
print("     LIVE CUSTOMER CHURN PREDICTOR      ")
print("="*40)
print("Please enter data for your custom selected columns:")

try:
    # --- Input 1: Age ---
    user_age = float(input("1. Enter Customer Age (e.g., 25): "))
    
    # --- Input 2: Usage Frequency ---
    user_usage = float(input("2. Enter Usage Frequency (e.g., times used per month): "))
    
    # --- Input 3: Payment Delay ---
    user_delay = float(input("3. Enter Payment Delay (e.g., days delayed): "))
    
    # --- Input 4: Subscription Type ---
    sub_options = list(label_encoders["Subscription Type"].classes_)
    user_sub = input(f"4. Enter Subscription Type ({'/'.join(sub_options)}): ").strip().capitalize()
    
    # Transform user input text into the correct numeric code
    sub_encoded = label_encoders["Subscription Type"].transform([user_sub])[0]

    # Structure inputs for model processing (Must match training feature order exactly)
    live_data = np.array([[user_age, user_usage, user_delay, sub_encoded]])
    
    # Generate predictions and probabilities
    prediction = model.predict(live_data)
    probabilities = model.predict_proba(live_data)

    print("\n" + "="*35)
    print("        PREDICTION RESULT        ")
    print("="*35)
    if prediction[0] == 1:
        print(" RESULT: Customer is LIKELY TO CHURN.")
        print(f" Risk Score: {probabilities[0][1]*100:.1f}% confidence.")
    else:
        print("RESULT: Customer is LIKELY TO REMAIN ACTIVE.")
        print(f"Stability Score: {probabilities[0][0]*100:.1f}% confidence.")
    print("="*35)

except (ValueError, KeyError):
    print("\n Input Error: Please ensure all inputs are valid and match the expected formats. Exiting program.")