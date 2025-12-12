import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("C:\\Programming\\Airline Passenegr Prediction\\airline_extended_final.csv")

# Features
features = [
    'Flight_Duration', 'Distance', 'Ticket_Price', 'Passenger_Age',
    'Satisfaction_Score', 'Flight_Delay', 'Loyalty_Points',
    'Booking_Lead_Time', 'Luggage_Weight'
]

X = df[features]

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA (full for scree plot)
pca_full = PCA()
pca_full.fit(X_scaled)

# Scree Plot
explained_variance = pca_full.explained_variance_ratio_

plt.figure(figsize=(8, 6))
plt.plot(
    range(1, len(explained_variance) + 1),
    explained_variance,
    marker='o',
    linestyle='--'
)
plt.title('Scree Plot')
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.grid(True)
plt.xticks(range(1, len(explained_variance) + 1))
plt.show()

# PCA (2 components)
pca = PCA(n_components=2)
pca_components = pca.fit_transform(X_scaled)

# PCA Scatter Plot
plt.figure(figsize=(8, 6))
plt.scatter(
    pca_components[:, 0], pca_components[:, 1],
    s=10,
    alpha=0.5,
    c='orange'
)
plt.title('PCA - 2D Projection')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True)
plt.show()

# Factor Analysis
fa = FactorAnalysis(n_components=2, random_state=42)
fa_components = fa.fit_transform(X_scaled)

# Factor Analysis Scatter Plot
plt.figure(figsize=(8, 6))
plt.scatter(
    fa_components[:, 0], fa_components[:, 1],
    s=10,
    alpha=0.5,
    c='green'
)
plt.title('Factor Analysis - 2D Projection')
plt.xlabel('Factor 1')
plt.ylabel('Factor 2')
plt.grid(True)
plt.show()


print("\nPCA Loadings:")
loadings_pca = pd.DataFrame(
    pca.components_.T,
    columns=['PC1', 'PC2'],
    index=features
)
print(loadings_pca)

print("\nFactor Analysis Loadings:")
loadings_fa = pd.DataFrame(
    fa.components_.T,
    columns=['Factor1', 'Factor2'],
    index=features
)
print(loadings_fa)
