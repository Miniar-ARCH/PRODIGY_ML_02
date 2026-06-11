import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Charger les données
data = pd.read_csv("Mall_Customers.csv")

# Variables utilisées pour le clustering
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Méthode du coude (Elbow Method)
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Nombre de clusters")
plt.ylabel("WCSS")
plt.show()

# Création du modèle K-Means
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

# Attribution des clusters
data['Cluster'] = kmeans.fit_predict(X)

# Affichage des clusters
plt.figure(figsize=(8,6))

plt.scatter(
    data['Annual Income (k$)'],
    data['Spending Score (1-100)'],
    c=data['Cluster']
)

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=200,
    marker='X'
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.show()

print(data.head())