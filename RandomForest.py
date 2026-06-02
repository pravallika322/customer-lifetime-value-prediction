# =========================================
# ADVANCED CLV MODEL (FEATURES + RANDOM FOREST)
# =========================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# =========================================
# LOAD DATA
# =========================================

file_path = r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\output\cleaned_data.csv"

df = pd.read_csv(file_path)

print("✅ Data loaded")

# =========================================
# FEATURE ENGINEERING (ADVANCED)
# =========================================

# convert date
df['transaction_date'] = pd.to_datetime(df['transaction_date'])

# Customer tenure (days)
snapshot_date = df['transaction_date'].max() + pd.Timedelta(days=1)

customer_features = df.groupby('customer_id').agg({
    'transaction_date': [
        lambda x: (snapshot_date - x.min()).days,   # tenure
        lambda x: (snapshot_date - x.max()).days    # recency
    ],
    'transaction_id': 'count',
    'TotalPrice': ['sum', 'mean']
})

# flatten columns
customer_features.columns = [
    'Tenure', 'Recency', 'Frequency', 'Monetary', 'AvgPurchase'
]

customer_features = customer_features.reset_index()

print("✅ Advanced features created")
print(customer_features.head())

# =========================================
# FEATURES & TARGET
# =========================================

X = customer_features[['Tenure', 'Recency', 'Frequency', 'AvgPurchase']]
y = customer_features['Monetary']

# =========================================
# SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================================
# RANDOM FOREST MODEL
# =========================================

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("✅ Random Forest model trained")

# =========================================
# PREDICTIONS
# =========================================

y_pred = model.predict(X_test)

# =========================================
# EVALUATION
# =========================================

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 MODEL PERFORMANCE:")
print("MAE:", mae)
print("R2 Score (Accuracy):", r2)

# =========================================
# FEATURE IMPORTANCE
# =========================================

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\n🔥 Feature Importance:")
print(importance)

# =========================================
# SAVE RESULTS
# =========================================

results = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

results.to_csv("output/advanced_predictions.csv", index=False)

print("\n💾 Advanced predictions saved")
