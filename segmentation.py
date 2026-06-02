# =========================================
# STEP 2: CUSTOMER SEGMENTATION (RFM)
# =========================================

import pandas as pd

# =========================================
# LOAD RFM DATA
# =========================================

file_path = r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\output\rfm_step1.csv"

rfm = pd.read_csv(file_path)

print("✅ RFM data loaded")
print(rfm.head())

# =========================================
# RFM SCORING
# =========================================

# Recency (low is good → reverse scoring)
rfm['R_score'] = pd.qcut(rfm['Recency'], 4, labels=[4,3,2,1])

# Frequency (high is good)
rfm['F_score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1,2,3,4])

# Monetary (high is good)
rfm['M_score'] = pd.qcut(rfm['Monetary'], 4, labels=[1,2,3,4])

# Combine scores
rfm['RFM_Score'] = (
    rfm['R_score'].astype(str) +
    rfm['F_score'].astype(str) +
    rfm['M_score'].astype(str)
)

print("\n✅ RFM scoring completed")
print(rfm.head())

# =========================================
# CUSTOMER SEGMENTS
# =========================================

def segment_customer(row):
    if row['RFM_Score'] == '444':
        return 'High Value'
    elif row['RFM_Score'][1:] == '44':
        return 'Loyal'
    elif row['RFM_Score'][0] == '4':
        return 'Recent'
    elif row['RFM_Score'][2] == '4':
        return 'Big Spender'
    else:
        return 'Low Value'

rfm['Segment'] = rfm.apply(segment_customer, axis=1)

print("\n📊 Segment counts:")
print(rfm['Segment'].value_counts())

# =========================================
# SAVE FILE
# =========================================

rfm.to_csv(r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\output\rfm_segmented.csv", index=False)

print("\n💾 Segmented data saved")