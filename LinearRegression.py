# =========================================
# STEP 4: CLV PREDICTION MODEL
# =========================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# =========================================
# LOAD DATA
# =========================================

file_path = r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\output\rfm_segmented.csv"

rfm = pd.read_csv(file_path)

print("✅ Data loaded")
print(rfm.head())

# =========================================
# FEATURES & TARGET
# =========================================

# Input features
X = rfm[['Recency', 'Frequency']]

# Target (CLV)
y = rfm['Monetary']

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================================
# MODEL TRAINING
# =========================================

model = LinearRegression()
model.fit(X_train, y_train)

print("✅ Model trained")

# =========================================
# PREDICTION
# =========================================

y_pred = model.predict(X_test)

# =========================================
# EVALUATION
# =========================================

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Evaluation:")
print("MAE:", mae)
print("R2 Score:", r2)

# =========================================
# SAMPLE OUTPUT
# =========================================

results = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

print("\n🔍 Sample Predictions:")
print(results.head())

# =========================================
# SAVE RESULTS
# =========================================

results.to_csv("output/model_predictions.csv", index=False)

print("\n💾 Predictions saved")