# =========================================
# XGBOOST CLV MODEL
# =========================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

# =========================================
# LOAD DATA
# =========================================

file_path = r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\output\cleaned_data.csv"

df = pd.read_csv(file_path)

print("✅ Data loaded")

# =========================================
# FEATURE ENGINEERING
# =========================================

df['transaction_date'] = pd.to_datetime(df['transaction_date'])

snapshot_date = df['transaction_date'].max() + pd.Timedelta(days=1)

customer_features = df.groupby('customer_id').agg({
    'transaction_date': [
        lambda x: (snapshot_date - x.min()).days,   # Tenure
        lambda x: (snapshot_date - x.max()).days    # Recency
    ],
    'transaction_id': 'count',
    'TotalPrice': ['sum', 'mean']
})

customer_features.columns = [
    'Tenure', 'Recency', 'Frequency', 'Monetary', 'AvgPurchase'
]

customer_features = customer_features.reset_index()

print("✅ Features ready")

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
# XGBOOST MODEL
# =========================================

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

print("✅ XGBoost model trained")

# =========================================
# PREDICTION
# =========================================

y_pred = model.predict(X_test)

# =========================================
# EVALUATION
# =========================================

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 MODEL PERFORMANCE:")
print("MAE:", mae)
print("R2 Score:", r2)

# =========================================
# SAVE RESULTS
# =========================================

results = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

results.to_csv("output/xgboost_predictions.csv", index=False)

print("\n💾 XGBoost predictions saved")