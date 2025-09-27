import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import numpy as np

# =======================
# Load dataset
# =======================
dataset = pd.read_csv(r"C:\Users\TECHNOSELLERS\Downloads\archive (7)\BRCA.csv")

# Dates ko numeric banado (Followup_Days)
dataset["Date_of_Surgery"] = pd.to_datetime(dataset["Date_of_Surgery"], errors="coerce")
dataset["Date_of_Last_Visit"] = pd.to_datetime(dataset["Date_of_Last_Visit"], errors="coerce")
dataset["Followup_Days"] = (dataset["Date_of_Last_Visit"] - dataset["Date_of_Surgery"]).dt.days

# =======================
# Handle NaN (missing values)
# =======================
# Sabhi NaN ko 0 fill kar dete hain
dataset = dataset.fillna(0)

# =======================
# Encode categorical columns
# =======================
categorical_cols = dataset.select_dtypes(include=["object"]).columns.tolist()

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    dataset[col] = dataset[col].astype(str)   # convert NaN (0) to string
    dataset[col] = le.fit_transform(dataset[col])
    encoders[col] = le

# =======================
# Prepare features and target
# =======================
X = dataset.drop(columns=["Patient_ID", "Date_of_Surgery", "Date_of_Last_Visit", "Patient_Status"])
y = dataset["Patient_Status"]

# =======================
# Train-test split
# =======================
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =======================
# Train model
# =======================
lr = LogisticRegression(max_iter=1000)
lr.fit(x_train, y_train)

print("✅ Model training complete!")
print("🔹 Test Accuracy:", lr.score(x_test, y_test))
print("🔹 Train Accuracy:", lr.score(x_train, y_train))

# =======================
# Prediction Loop
# =======================
print("\n=== Patient Prediction System ===")

while True:
    print("\nEnter patient details for prediction:")

    try:
        # Input details
        age = float(input("Age: "))
        gender = input("Gender (MALE/FEMALE): ")
        pr_status = input("PR status (Positive/Negative): ")
        her2_status = input("HER2 status (Positive/Negative): ")
        surgery_type = input("Surgery_type (Lumpectomy/Other/Modified Radical Mastectomy): ")
        tumour_stage = input("Tumour_Stage (I/II/III/IV): ")
        protein1 = float(input("Protein1: "))
        protein2 = float(input("Protein2: "))
        protein3 = float(input("Protein3: "))
        protein4 = float(input("Protein4: "))
        followup_days = int(input("Followup_Days: "))

        # Encode inputs
        input_data = {
            "Age": age,
            "Gender": encoders["Gender"].transform([gender])[0],
            "PR status": encoders["PR status"].transform([pr_status])[0],
            "HER2 status": encoders["HER2 status"].transform([her2_status])[0],
            "Surgery_type": encoders["Surgery_type"].transform([surgery_type])[0],
            "Tumour_Stage": encoders["Tumour_Stage"].transform([tumour_stage])[0],
            "Protein1": protein1,
            "Protein2": protein2,
            "Protein3": protein3,
            "Protein4": protein4,
            "Followup_Days": followup_days
        }

        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])

        # Predict
        prediction = lr.predict(input_df)[0]
        status = encoders["Patient_Status"].inverse_transform([prediction])[0]

        print(f"\n🔮 Prediction: Patient is likely '{status}'")

    except Exception as e:
        print(f"⚠️ Error: {e}")

    cont = input("\nDo you want to test another patient? (yes/no): ")
    if cont.lower() != "yes":
        break
