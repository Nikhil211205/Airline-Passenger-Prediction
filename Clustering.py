import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load the dataset
df = pd.read_csv("C:\\Programming\\Airline Passenegr Prediction\\airline_extended_final.csv")

# 1. Feature Selection
# Use only numerical features for clustering
features = [
    'Flight_Duration', 'Distance', 'Ticket_Price', 'Passenger_Age',
    'Satisfaction_Score', 'Flight_Delay', 'Loyalty_Points',
    'Booking_Lead_Time', 'Luggage_Weight'
]

X = df[features]

#Data Preprocessing
# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method to find optimal k
inertia = []
K = range(1, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plot 1: Elbow Method Graph
plt.figure(figsize=(8, 5))
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal k')
plt.grid()
plt.show()

# K-Means Clustering
# Choose k = 3 (based on elbow plot)
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add the cluster labels to the dataframe
df['Cluster'] = clusters

# Visualization of Clusters
# Use PCA to reduce dimensions to 2D for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Plot 2: 2D Cluster Visualization
plt.figure(figsize=(8, 5))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='Set1')
plt.title('Clusters Visualization (PCA Reduced)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend(title='Cluster')
plt.grid()
plt.show()

# Plot 3: Cluster Count Bar Chart
plt.figure(figsize=(6, 4))
sns.countplot(x='Cluster', data=df, palette='Set2')
plt.title('Number of Data Points in Each Cluster')
plt.xlabel('Cluster')
plt.ylabel('Count')
plt.grid()
plt.show()

# Print Cluster Centers (after scaling)
print("\nCluster Centers (after scaling):")
print(pd.DataFrame(kmeans.cluster_centers_, columns=features))

#Print Number of points in each cluster
print("\nNumber of data points in each cluster:")
print(df['Cluster'].value_counts())

#Print First 5 rows with cluster assignment
print("\nFirst 5 rows with cluster labels:")
print(df[['Cluster'] + features].head())

# Print Mean feature values for each cluster
print("\nMean feature values for each cluster:")
print(df.groupby('Cluster')[features].mean())

