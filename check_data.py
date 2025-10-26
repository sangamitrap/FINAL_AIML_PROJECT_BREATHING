import pandas as pd
import numpy as np

# Load the data
df = pd.read_csv('breath_identifier/data/ai_breath_identifier_dataset.csv')

# Basic information
print("=== Data Overview ===")
print(f"Number of rows: {len(df)}")
print(f"Number of columns: {len(df.columns)}")
print("\n=== First 5 rows ===")
print(df.head())

# Check for missing values
print("\n=== Missing Values ===")
print(df.isnull().sum())

# Check data types
print("\n=== Data Types ===")
print(df.dtypes)

# Check for duplicate rows
print("\n=== Duplicate Rows ===")
print(f"Number of duplicate rows: {df.duplicated().sum()}")

# Basic statistics
print("\n=== Basic Statistics ===")
print(df.describe())

# Check target variable distribution
print("\n=== Target Variable Distribution ===")
print(df['Target'].value_counts())

# Check for constant columns
print("\n=== Constant Columns ===")
print(f"Number of constant columns: {len([col for col in df.columns if df[col].nunique() == 1])}")

# Check for infinite values
print("\n=== Infinite Values ===")
print(f"Number of infinite values: {np.isinf(df.select_dtypes(include=[np.number])).sum().sum()}")
