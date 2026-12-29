
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Create artifacts folder if needed
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)
print("\nClass distribution:")
print(df["Class"].value_counts())

print("\nMissing values:", df.isnull().sum().sum())

# Plot class distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Class")
plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.savefig(ARTIFACTS_DIR / "class_distribution.png")
plt.close()

# Plot transaction amounts
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Amount", hue="Class", bins=50)
plt.title("Transaction Amount Distribution")
plt.savefig(ARTIFACTS_DIR / "transaction_amounts.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts saved in artifacts folder.")
