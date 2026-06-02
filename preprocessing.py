# =========================================
# CUSTOMER LIFETIME VALUE - PREPROCESSING
# (CUSTOM DATASET VERSION)
# =========================================

import pandas as pd
import datetime as dt
import os

# =========================================
# FILE PATH
# =========================================

file_path = r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\archive (5)\online_retail_monthly.xlsx"

# =========================================
# LOAD DATA
# =========================================

try:
    df = pd.read_excel(file_path)
    print("✅ Data loaded successfully")
except Exception as e:
    print("❌ Error loading file:", e)
    exit()

# =========================================
# CHECK DATA
# =========================================

print("\n🔍 First 5 rows:")
print(df.head())

print("\n📊 Columns:")
print(df.columns)

print("\n❗ Missing values:")
print(df.isnull().sum())

# =========================================
# DATA CLEANING
# =========================================

print("\n🧹 Cleaning data...")

# remove missing customer_id
df = df.dropna(subset=['customer_id'])

# remove invalid values
df = df[df['quantity'] > 0]
df = df[df['price'] > 0]

# remove duplicates
df = df.drop_duplicates()

print("✅ Cleaning done")

# =========================================
# FEATURE ENGINEERING
# =========================================

print("\n⚙️ Creating features...")

# convert datatypes
df['transaction_date'] = pd.to_datetime(df['transaction_date'])
df['customer_id'] = df['customer_id'].astype(int)

# use existing amount column
df['TotalPrice'] = df['transaction_amount']

print("✅ Feature creation done")

# =========================================
# OUTLIER REMOVAL
# =========================================

print("\n📉 Removing outliers...")

upper_limit = df['TotalPrice'].quantile(0.99)
df = df[df['TotalPrice'] <= upper_limit]

print("✅ Outliers removed")

# =========================================
# RFM CALCULATION
# =========================================

print("\n📊 Creating RFM features...")

snapshot_date = df['transaction_date'].max() + dt.timedelta(days=1)

rfm = df.groupby('customer_id').agg({
    'transaction_date': lambda x: (snapshot_date - x.max()).days,
    'transaction_id': 'count',
    'TotalPrice': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

print("✅ RFM created")
print(rfm.head())

# =========================================
# SAVE OUTPUT
# =========================================

if not os.path.exists("output"):
    os.makedirs("output")

df.to_csv("output/cleaned_data.csv", index=False)
rfm.to_csv("output/rfm_data.csv")

print("\n💾 Files saved in 'output' folder")

# =========================================
# DONE
# =========================================

print("\n🚀 PREPROCESSING COMPLETED SUCCESSFULLY")