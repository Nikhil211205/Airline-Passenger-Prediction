import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

file_path = "C:\\Programming\\Airline Passenegr Prediction\\airline_extended_final.csv"
df = pd.read_csv(file_path)

# Daataset information
print(" Dataset Overview:")
print(df.info())

# Display first 5 rows
print("\n First 5 Rows:")
print(df.head(5))

# Check for missing values
print("\n Missing Values:")
print(df.isnull().sum())

# Summary statistics 
print("\n Summary Statistics:")
print(df.describe())

# datetime format 
if 'Flight_Date' in df.columns:
    df['Flight_Date'] = pd.to_datetime(df['Flight_Date'])

# Univariate Analysis(Passenger Age)
plt.figure(figsize=(12,6))
sns.histplot(df['Passenger_Age'], bins=30, kde=True, color='orange')
plt.title("Distribution of Passenger Age")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Univariate Analysis(Ticket Price)
plt.figure(figsize=(12,6))
sns.kdeplot(df['Ticket_Price'], color='green', linewidth=2)
plt.title("Distribution of Ticket Prices")
plt.xlabel("Ticket Price")
plt.ylabel("Frequency")
plt.show()

# Bivariate Analysis(Ticket Price vs Flight Duration)
plt.figure(figsize=(12,6))
sns.scatterplot(x=df['Flight_Duration'], y=df['Ticket_Price'], alpha=0.5)
plt.title("Ticket Price vs Flight Duration")
plt.xlabel("Flight Duration (minutes)")
plt.ylabel("Ticket Price ($)")
plt.show()

# Correlation Analysis
numeric_df = df.select_dtypes(include=['number'])

# correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap (Numerical Features)")
plt.show()

# Categorical Analysis
plt.figure(figsize=(10,6))
sns.countplot(x=df['Class'], palette="Set2")
plt.title("Count of Passenger Classes")
plt.xlabel("Flight Class")
plt.ylabel("Count")
plt.show()

# Outlier Detection(Boxplot)
plt.figure(figsize=(10,6))
sns.boxplot(y=df['Airline'], color="red")
plt.title("Boxplot of Airline(Outlier Detection)")
plt.show()
