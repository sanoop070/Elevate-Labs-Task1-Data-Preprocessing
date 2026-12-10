import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

NUM_COLS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CAT_COLS = ["species", "island", "sex"]


def load_data(data_dir: Path) -> pd.DataFrame:
    """Load Palmer Penguins dataset and persist raw snapshot."""
    data_dir.mkdir(parents=True, exist_ok=True)
    df = sns.load_dataset("penguins")
    raw_path = data_dir / "raw_penguins.csv"
    df.to_csv(raw_path, index=False)
    logger.info("Loaded raw dataset with shape %s -> %s", df.shape, raw_path)
    return df


def save_missing_plot(df: pd.DataFrame, plots_dir: Path) -> None:
    """Generate null-value diagnostic heatmap before imputation."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis", yticklabels=False)
    plt.title("Missing Values Distribution (Raw Dataset)")
    plt.tight_layout()
    plt.savefig(plots_dir / "missing_values.png", dpi=150)
    plt.close()


def filter_outliers_iqr(
    df: pd.DataFrame, num_cols: list[str], plots_dir: Path, factor: float = 1.5
) -> pd.DataFrame:
    """Plot pre-filter boxplots and remove IQR outliers across numerical features."""
    plt.figure(figsize=(10, 5))
    df[num_cols].boxplot()
    plt.title("Numerical Features Outlier Check (IQR Method)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(plots_dir / "outliers_iqr.png", dpi=150)
    plt.close()

    q1 = df[num_cols].quantile(0.25)
    q3 = df[num_cols].quantile(0.75)
    iqr = q3 - q1
    mask = ~((df[num_cols] < (q1 - factor * iqr)) | (df[num_cols] > (q3 + factor * iqr))).any(axis=1)
    filtered = df.loc[mask].reset_index(drop=True)
    logger.info("IQR outlier filter (factor=%.1f): %d -> %d rows", factor, len(df), len(filtered))
    return filtered


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build leakage-free Scikit-Learn ColumnTransformer for imputation, encoding, and scaling."""
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ]
    )


def save_correlation_plot(df_processed: pd.DataFrame, plots_dir: Path) -> None:
    """Generate post-processing feature correlation heatmap."""
    plt.figure(figsize=(9, 7))
    sns.heatmap(df_processed.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Matrix (Preprocessed)")
    plt.tight_layout()
    plt.savefig(plots_dir / "correlation_matrix.png", dpi=150)
    plt.close()


def run_pipeline(test_size: float, random_state: int, iqr_factor: float) -> None:
    data_dir = Path("data")
    plots_dir = Path("plots")

    df = load_data(data_dir)
    save_missing_plot(df, plots_dir)
    df_clean = filter_outliers_iqr(df, NUM_COLS, plots_dir, factor=iqr_factor)

    # Leakage-free train/test split prior to fitting imputers & scalers
    train_df, test_df = train_test_split(
        df_clean, test_size=test_size, random_state=random_state, stratify=df_clean["species"]
    )
    preprocessor = build_preprocessor(NUM_COLS, CAT_COLS)

    X_train = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)
    feature_names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]

    train_out = pd.DataFrame(X_train, columns=feature_names)
    test_out = pd.DataFrame(X_test, columns=feature_names)
    full_out = pd.concat([train_out, test_out], ignore_index=True)

    train_out.to_csv(data_dir / "train_processed.csv", index=False)
    test_out.to_csv(data_dir / "test_processed.csv", index=False)
    full_out.to_csv(data_dir / "cleaned_penguins.csv", index=False)

    save_correlation_plot(train_out, plots_dir)
    logger.info(
        "Saved train %s, test %s, and full %s datasets to %s/",
        train_out.shape,
        test_out.shape,
        full_out.shape,
        data_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leakage-free data preprocessing pipeline.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split fraction.")
    parser.add_argument("--random-state", type=int, default=42, help="Reproducibility seed.")
    parser.add_argument("--iqr-factor", type=float, default=1.5, help="IQR outlier threshold multiplier.")
    args = parser.parse_args()
    run_pipeline(args.test_size, args.random_state, args.iqr_factor)
