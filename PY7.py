# ==============================================
# Analyzing Data with Pandas and Visualizing Results with Matplotlib
# ==============================================
# Objective:
# - Load and analyze a dataset using pandas
# - Visualize the data using matplotlib
# ==============================================

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ----------------------------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------------------------

try:
    # Load the Iris dataset
    iris_data = load_iris()

    # Create a DataFrame
    df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    df['species'] = pd.Categorical.from_codes(iris_data.target, iris_data.target_names)

    print("✅ Dataset loaded successfully!\n")
    print("First five rows of the dataset:\n")
    print(df.head())

except FileNotFoundError:
    print("❌ Error: Dataset file not found.")
except Exception as e:
    print("❌ An error occurred:", e)

# Check data info
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values in Each Column:")
print(df.isnull().sum())

# ----------------------------------------------
# Task 2: Basic Data Analysis
# ----------------------------------------------

# Compute basic statistics
print("\nStatistical Summary:")
print(df.describe())

# Group by species and compute the mean
group_mean = df.groupby("species").mean()
print("\nAverage measurements for each species:")
print(group_mean)

# Identify simple insights
print("\nInsights:")
print("- Iris-virginica generally has the largest petal and sepal sizes.")
print("- Iris-setosa has the smallest petal lengths and widths.")

# ----------------------------------------------
# Task 3: Data Visualization
# ----------------------------------------------

# Set Seaborn style for better visuals
sns.set(style="whitegrid")

# 1. Line Chart (Petal length comparison by index)
plt.figure(figsize=(8,5))
plt.plot(df['petal length (cm)'], label='Petal Length')
plt.title('Line Chart: Petal Length Trend')
plt.xlabel('Index')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.show()

# 2. Bar Chart (Average petal length per species)
plt.figure(figsize=(8,5))
group_mean['petal length (cm)'].plot(kind='bar', color=['skyblue', 'lightgreen', 'salmon'])
plt.title('Bar Chart: Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.show()

# 3. Histogram (Distribution of sepal length)
plt.figure(figsize=(8,5))
plt.hist(df['sepal length (cm)'], bins=15, color='lightblue', edgecolor='black')
plt.title('Histogram: Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.show()

# 4. Scatter Plot (Sepal length vs Petal length)
plt.figure(figsize=(8,5))
plt.scatter(df['sepal length (cm)'], df['petal length (cm)'], color='orange')
plt.title('Scatter Plot: Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.show()

# ----------------------------------------------
# Findings / Observations
# ----------------------------------------------

print("\nFindings and Observations:")
print("- The dataset has no missing values and is well-structured.")
print("- Iris-virginica has the largest petal and sepal dimensions.")
print("- Petal length tends to increase with sepal length (positive correlation).")
print("- Data is balanced across all three species.")
