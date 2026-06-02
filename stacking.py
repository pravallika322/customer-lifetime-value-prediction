# =========================================
# STACKING ENSEMBLE MODEL
# =========================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

# LOAD DATA
df = pd.read_csv("output/cleaned_data.csv")

df['transaction_date'] = pd.to_datetime(df['transaction_date'])
snapshot_date = df['transaction_date'].max() + pd.Timedelta(days=1)

# FEATURES
features = df.groupby('customer_id').agg({
    'transaction_date': [
        lambda x: (snapshot_date - x.min()).days,
        lambda x: (snapshot_date - x.max()).days
    ],
    'transaction_id': 'count',
    'TotalPrice': ['sum', 'mean']
})

features.columns = ['Tenure','Recency','Frequency','Monetary','AvgPurchase']
features = features.reset_index()

X = features[['Tenure','Recency','Frequency','AvgPurchase']]
y = features['Monetary']

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# BASE MODELS
rf = RandomForestRegressor(n_estimators=100, random_state=42)
xgb = XGBRegressor(n_estimators=150, random_state=42)
lr = LinearRegression()

# STACKING
model = StackingRegressor(
    estimators=[
        ('rf', rf),
        ('xgb', xgb)
    ],
    final_estimator=lr
)

model.fit(X_train, y_train)

# PREDICT
y_pred = model.predict(X_test)

# EVALUATE
print("\n📊 STACKING MODEL PERFORMANCE")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))