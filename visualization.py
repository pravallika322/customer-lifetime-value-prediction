# =========================================
# STEP 3: VISUALIZATION (SAVE GRAPHS)
# =========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =========================================
# LOAD DATA
# =========================================

file_path = r"C:\Users\nidad\OneDrive\Desktop\customer lifetime value prediction\output\rfm_segmented.csv"

rfm = pd.read_csv(file_path)

print("✅ Data loaded")

# =========================================
# CREATE OUTPUT FOLDER
# =========================================

if not os.path.exists("graphs"):
    os.makedirs("graphs")

# =========================================
# 1. SEGMENT DISTRIBUTION
# =========================================

plt.figure()
rfm['Segment'].value_counts().plot(kind='bar')
plt.title("Customer Segment Distribution")
plt.xlabel("Segment")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.savefig("graphs/segment_distribution.png")
plt.close()

# =========================================
# 2. RECENCY DISTRIBUTION
# =========================================

plt.figure()
sns.histplot(rfm['Recency'], bins=30)
plt.title("Recency Distribution")
plt.savefig("graphs/recency_distribution.png")
plt.close()

# =========================================
# 3. FREQUENCY DISTRIBUTION
# =========================================

plt.figure()
sns.histplot(rfm['Frequency'], bins=30)
plt.title("Frequency Distribution")
plt.savefig("graphs/frequency_distribution.png")
plt.close()

# =========================================
# 4. MONETARY DISTRIBUTION
# =========================================

plt.figure()
sns.histplot(rfm['Monetary'], bins=30)
plt.title("Monetary Distribution")
plt.savefig("graphs/monetary_distribution.png")
plt.close()

# =========================================
# 5. CORRELATION HEATMAP
# =========================================

plt.figure()
sns.heatmap(rfm[['Recency','Frequency','Monetary']].corr(), annot=True)
plt.title("RFM Correlation Heatmap")
plt.savefig("graphs/correlation_heatmap.png")
plt.close()

print("💾 All graphs saved in 'graphs' folder")