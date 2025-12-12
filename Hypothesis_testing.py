import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from itertools import combinations  # for automatic cluster pair generation
import os

df = pd.read_csv("C:\\Programming\\Airline Passenegr Prediction\\airline_extended_final.csv")
features = [
    'Flight_Duration', 'Distance', 'Ticket_Price', 'Passenger_Age',
    'Satisfaction_Score', 'Flight_Delay', 'Loyalty_Points',
    'Booking_Lead_Time', 'Luggage_Weight'
]

X = df[features]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Perform KMeans clustering (k=3)
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Automatically find all cluster pairs
unique_clusters = df['Cluster'].unique()
cluster_pairs = list(combinations(unique_clusters, 2))  

# Mann-Whitney U Test
results = []
for feature in features:
    for cluster_a, cluster_b in cluster_pairs:
        group_a = df[df['Cluster'] == cluster_a][feature]
        group_b = df[df['Cluster'] == cluster_b][feature]
        
        # Perform the Mann-Whitney U Test
        stat, p = mannwhitneyu(group_a, group_b, alternative='two-sided')
        results.append({
            'Feature': feature,
            'Cluster 1': cluster_a,
            'Cluster 2': cluster_b,
            'U Statistic': stat,
            'P-Value': p,
            'Significant (p < 0.05)': 'Yes' if p < 0.05 else 'No'
        })
# Create a DataFrame for the results
results_df = pd.DataFrame(results)
print(results_df)

