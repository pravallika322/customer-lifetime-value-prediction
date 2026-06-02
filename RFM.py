# =========================================
# STEP 1: RFM ANALYSIS
# =========================================

import pandas as pd
import datetime as dt

# =========================================
# LOAD CLEANED DATA
# =========================================

file_path = r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\output\cleaned_data.csv"

df = pd.read_csv(file_path)

print("✅ Cleaned data loaded")
print(df.head())

# =========================================
# CONVERT DATE FORMAT
# =========================================

df['transaction_date'] = pd.to_datetime(df['transaction_date'])

# =========================================
# CREATE RFM
# =========================================

# reference date
snapshot_date = df['transaction_date'].max() + dt.timedelta(days=1)

# RFM calculation
rfm = df.groupby('customer_id').agg({
    'transaction_date': lambda x: (snapshot_date - x.max()).days,
    'transaction_id': 'count',
    'TotalPrice': 'sum'
})

# rename columns
rfm.columns = ['Recency', 'Frequency', 'Monetary']

print("\n✅ RFM created")
print(rfm.head())

# =========================================
# BASIC STATS
# =========================================

print("\n📊 RFM Statistics")
print(rfm.describe())

# =========================================
# SAVE RFM DATA
# =========================================

rfm.to_csv(r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\output\rfm_step1.csv")

print("\n💾 RFM file saved")