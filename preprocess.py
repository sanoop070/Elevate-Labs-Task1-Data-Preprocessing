import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

os.makedirs("data", exist_ok=True)
os.makedirs("plots", exist_ok=True)

df = sns.load_dataset("penguins")
df.to_csv("data/raw_penguins.csv", index=False)

print(f"Raw shape: {df.shape}")
print("Nulls before cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])

plt.figure(figsize=(7, 4))
sns.heatmap(df.isnull(), cbar=False, cmap="mako", yticklabels=False)
plt.title("Missing Values Distribution")
plt.tight_layout()
plt.savefig("plots/missing_values.png", dpi=300)
plt.close()

num_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

df["sex"] = df["sex"].fillna(df["sex"].mode()[0])

fig, axes = plt.subplots(2, len(num_cols), figsize=(12, 6))
for i, col in enumerate(num_cols):
    sns.boxplot(y=df[col], ax=axes[0, i], color="#e07a5f")
    axes[0, i].set_title(f"{col} (raw)")

df_clean = df.copy()
for col in num_cols:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    df_clean = df_clean[(df_clean[col] >= q1 - 1.5 * iqr) & (df_clean[col] <= q3 + 1.5 * iqr)]

for i, col in enumerate(num_cols):
    sns.boxplot(y=df_clean[col], ax=axes[1, i], color="#81b29a")
    axes[1, i].set_title(f"{col} (clean)")

plt.tight_layout()
plt.savefig("plots/outliers_iqr.png", dpi=300)
plt.close()

df_clean["sex"] = df_clean["sex"].map({"Male": 0, "Female": 1})
df_clean = pd.get_dummies(df_clean, columns=["species", "island"], drop_first=True, dtype=int)

scaler = StandardScaler()
df_clean[num_cols] = scaler.fit_transform(df_clean[num_cols])

plt.figure(figsize=(8, 6))
sns.heatmap(df_clean.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("plots/correlation_matrix.png", dpi=300)
plt.close()

df_clean.to_csv("data/cleaned_penguins.csv", index=False)
print(f"Final shape: {df_clean.shape}")
print("Saved cleaned dataset and plots successfully.")
