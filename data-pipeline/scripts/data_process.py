import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load data
df = pd.read_csv(r'../data/raw/train_period_1.csv')
print(df.head())

# Copy dataframe
df_processed = df.copy()

# Keep the first occurrence and remove subsequent duplicates
df_processed = df_processed.drop_duplicates(subset=['CustomerID'], keep='first')

# Drop rows with missing values
df_processed = df_processed.dropna()

# Count duplicate CustomerIDs
duplicate_count = df_processed.duplicated(subset=['CustomerID']).sum()
print(f"Number of duplicate CustomerIDs: {duplicate_count}")

# View duplicate rows
duplicates = df_processed[df_processed.duplicated(subset=['CustomerID'], keep=False)]
print(duplicates.sort_values(by='CustomerID').head())

# Convert data types
df_processed['CustomerID'] = df_processed['CustomerID'].astype("int64")

int_columns = ['Age', 'Tenure', 'Support Calls', 'Last Interaction']
for col in int_columns:
    df_processed[col] = df_processed[col].astype(int)

# Categorical features
categorical_features = ['Gender', 'Subscription Type', 'Contract Length']
for col in categorical_features:
    print(f"{col}: {df_processed[col].unique()}")

# One-hot encoding
df_encoded = pd.get_dummies(df_processed, columns=categorical_features, drop_first=True)

# Numerical features
numerical_features = [
    'Age', 'Tenure', 'Usage Frequency', 'Support Calls',
    'Payment Delay', 'Total Spend'
]

# Feature engineering
df_processed['Tenure_Age_Ratio'] = df_processed['Tenure'] / (df_processed['Age'] + 1)
df_processed['Spend_per_Usage'] = df_processed['Total Spend'] / (df_processed['Usage Frequency'] + 1)
df_processed['Support_Calls_per_Tenure'] = df_processed['Support Calls'] / (df_processed['Tenure'] + 1)

# Spending group
df_processed['Spending_Group'] = pd.qcut(
    df_processed['Total Spend'],
    q=4,
    labels=['Low', 'Medium', 'High', 'Very High']
)

# Tenure group
df_processed['Tenure_Group'] = pd.cut(
    df_processed['Tenure'],
    bins=[0, 12, 24, 36, 100],
    labels=['<1yr', '1-2yr', '2-3yr', '3+yr']
)

# Add new categorical features
categorical_features.extend(['Spending_Group', 'Tenure_Group'])

print(df_processed.head())

# Save processed CSV
out_dir = '../data/processed'
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'df_processed.csv')

df_processed.to_csv(out_path, index=False)
print(f"Exported df_processed to {out_path}")

# Convert to parquet
df = pd.read_csv(
    r"D:\DHCN\2025-2026\HK2\CongNgheMoi\prj_lt\aio2025-mlops-project01\data-pipeline\data\processed\df_processed.csv"
)

df.to_parquet(
    r"D:\DHCN\2025-2026\HK2\CongNgheMoi\prj_lt\aio2025-mlops-project01\data-pipeline\churn_feature_store\churn_features\feature_repo\data\processed_churn_data.parquet",
    index=False
)

print("Saved parquet file successfully.")