
# Analyzing Data with Pandas and Visualizing Results with Matplotlib


# Task 0: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Task 1: Load and Explore the Dataset
 

try:
    # Option 1: Load from CSV (replace with your file path if using your own dataset)
    # df = pd.read_csv("your_dataset.csv")

    # Option 2: Use the Iris dataset from sklearn
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame

    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("Error: File not found. Please check the dataset path.")
    df = None

# Show first 5 rows
print("First 5 rows of the dataset:")
print(df.head(), "\n")

# Dataset structure
print("Dataset info:")
print(df.info(), "\n")

# Check for missing values
print("Missing values per column:")
print(df.isnull().sum(), "\n")

# Clean dataset (if missing values exist, fill with mean)
df = df.fillna(df.mean(numeric_only=True))


# Task 2: Basic Data Analysis


# Summary statistics
print("Summary statistics:")
print(df.describe(), "\n")

# Grouping example: mean of features by species
if 'target' in df.columns:   # (Iris dataset)
    grouped = df.groupby("target").mean()
    print("Mean of numerical columns grouped by species (target):")
    print(grouped, "\n")


# Task 3: Data Visualization


plt.figure(figsize=(12, 8))

# 1. Line Chart (simulate a time trend using index)
plt.subplot(2, 2, 1)
df["sepal length (cm)"].plot(kind="line")
plt.title("Line Chart: Sepal Length over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")

# 2. Bar Chart (average petal length per species)
plt.subplot(2, 2, 2)
sns.barplot(x="target", y="petal length (cm)", data=df, ci=None)
plt.title("Bar Chart: Avg Petal Length per Species")
plt.xlabel("Species (target)")
plt.ylabel("Petal Length (cm)")

# 3. Histogram (distribution of sepal width)
plt.subplot(2, 2, 3)
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")

# 4. Scatter Plot (sepal length vs. petal length)
plt.subplot(2, 2, 4)
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], alpha=0.7, c=df["target"])
plt.title("Scatter Plot: Sepal vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")

plt.tight_layout()
plt.show()

