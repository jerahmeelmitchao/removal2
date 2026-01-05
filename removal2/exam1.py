import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


df = pd.read_excel("C:/removal2/EMPLOYEE_DATASET.xLsx")

# Count duplicate rows
duplicate_count = df.duplicated().sum()

# Display duplicate rows
duplicate_rows = df[df.duplicated()]

# Remove duplicates
df_no_duplicates = df.drop_duplicates()

df = df_no_duplicates

# Count missing values per column before filling
missing_values_before = df.isnull().sum()
print("Missing Values per Column (Before Filling):")
print(missing_values_before)

# WALAY MISSING SO DILI MAG FILL IN

  ##############################################################
    # OUTLIER DETECTION USING IQR
    ###########################################################

numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Scatter plot showing outliers visually
    plt.figure(figsize=(6, 4))
    plt.scatter(df.index, df[col], alpha=0.6)
    plt.axhline(lower_bound, color='red', linestyle='--',
                label='Lower Bound (Outlier Threshold)')
    plt.axhline(upper_bound, color='red', linestyle='--',
                label='Upper Bound (Outlier Threshold)')
    plt.title(f"Outlier Scatter Plot for {col}")
    plt.xlabel("Index")
    plt.ylabel(col)
    plt.legend()
    plt.grid(True)
    plt.show()

    # Apply IQR capping
    df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
    df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
    
    
    # ==========================
    # 3️⃣ SAVE CLEAN DATA
    # ==========================
    df.to_excel("C:/removal2/Clean_Data.xlsx", index=False)
    print("\nSaved as: C:/removal2/Clean_Data.xlsx.xlsx")
