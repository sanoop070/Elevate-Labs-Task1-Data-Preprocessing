# Task 1: Data Cleaning & Preprocessing

Preprocessing pipeline for the Palmer Penguins dataset built using Pandas, Seaborn, and Scikit-Learn.

### What was done
- Inspected schema and null distribution (`plots/missing_values.png`).
- Imputed missing numerical features with median values and categorical features (`sex`) with mode.
- Checked for and filtered outliers across all numerical features using the IQR method (`plots/outliers_iqr.png`).
- Encoded categorical features (`sex` via binary mapping; `species` and `island` via one-hot encoding with `drop_first=True`).
- Standardized numerical columns using `StandardScaler` and generated a correlation heatmap (`plots/correlation_matrix.png`).

### Outputs
![Missing Values](plots/missing_values.png)
![Outliers Check](plots/outliers_iqr.png)
![Correlation Matrix](plots/correlation_matrix.png)

### Run locally
    pip install -r requirements.txt
    python preprocess.py
