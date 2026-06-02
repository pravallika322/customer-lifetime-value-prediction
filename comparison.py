# =========================================
# MODEL COMPARISON - MULTIPLE VISUALS
# =========================================

import matplotlib.pyplot as plt
import numpy as np
import os

# =========================================
# DATA
# =========================================

models = ['Linear Regression', 'Random Forest', 'XGBoost']
mae = [880, 80, 195]
r2 = [0.55, 0.97, 0.80]

# create folder
if not os.path.exists("graphs"):
    os.makedirs("graphs")

x = np.arange(len(models))
width = 0.35

# =========================================
# 1. GROUPED BAR CHART
# =========================================

plt.figure()
plt.bar(x - width/2, mae, width, label='MAE')
plt.bar(x + width/2, r2, width, label='R2 Score')
plt.xticks(x, models, rotation=20)
plt.title("Model Comparison (MAE vs R2)")
plt.xlabel("Models")
plt.ylabel("Values")
plt.legend()
plt.savefig("graphs/grouped_bar_comparison.png")
plt.close()

# =========================================
# 2. MAE ONLY COMPARISON
# =========================================

plt.figure()
plt.bar(models, mae)
plt.title("MAE Comparison (Lower is Better)")
plt.xlabel("Models")
plt.ylabel("MAE")
plt.savefig("graphs/mae_comparison.png")
plt.close()

# =========================================
# 3. R2 SCORE ONLY COMPARISON
# =========================================

plt.figure()
plt.bar(models, r2)
plt.title("R2 Score Comparison (Higher is Better)")
plt.xlabel("Models")
plt.ylabel("R2 Score")
plt.savefig("graphs/r2_comparison.png")
plt.close()

# =========================================
# 4. LINE COMPARISON
# =========================================

plt.figure()
plt.plot(models, mae, marker='o', label='MAE')
plt.plot(models, r2, marker='o', label='R2 Score')
plt.title("Model Performance Comparison")
plt.xlabel("Models")
plt.legend()
plt.savefig("graphs/line_comparison.png")
plt.close()

# =========================================
# DONE
# =========================================

print("🔥 All comparison graphs saved in 'graphs' folder")