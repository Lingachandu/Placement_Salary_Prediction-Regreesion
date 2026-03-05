import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('placement.csv')

print("--- Data Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Target Variable Stats (salary_lpa) ---")
print(df['salary_lpa'].describe())

# Filter for placed students only
placed_df = df[df['placed'] == 1].drop(columns=['student_id', 'placed'])

print("\n--- Placed Students Stats ---")
print(placed_df.describe())

print("\n--- Categorical Columns ---")
cat_cols = placed_df.select_dtypes(include=['object']).columns.tolist()
print(cat_cols)
for col in cat_cols:
    print(f"{col}: {placed_df[col].unique()}")

# Quick correlation check for numerical cols
plt.figure(figsize=(12, 8))
sns.heatmap(placed_df.select_dtypes(exclude=['object']).corr(), annot=True, cmap='coolwarm')
plt.savefig('correlation_heatmap.png')
print("\nCorrelation heatmap saved to correlation_heatmap.png")
