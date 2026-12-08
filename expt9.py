
# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 2. Load Dataset
df = pd.read_csv("Country_data.csv")

print(df.head())
print(df.shape)

# 3. Select Features
X = df.drop("country", axis=1)

# 4. Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Elbow Method
wcss = []

for i in range(1, 11):
    model = KMeans(n_clusters=i, random_state=42, n_init=10)
    model.fit(X_scaled)
    wcss.append(model.inertia_)

# 6. Plot Elbow Graph
plt.plot(range(1, 11), wcss, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.grid()
plt.show()

# 7. Apply K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X_scaled)

# 8. Add Cluster Labels
df["Cluster"] = y_kmeans

print("\nCountries with Cluster Labels:")
print(df[["country", "Cluster"]].head(10))

# 9. Display Centroids
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
print("\nCluster Centroids:")
print(pd.DataFrame(centroids, columns=X.columns))

# 10. Display Cluster Counts and Countries
print("\nCluster Counts:")
print(df["Cluster"].value_counts().sort_index())

for i in range(3):
    print("\nCluster", i + 1)
    print(df[df["Cluster"] == i]["country"].tolist())

# 11. Model Evaluation
print("\nWCSS:", round(kmeans.inertia_, 3))
print("Silhouette Score:", round(silhouette_score(X_scaled, y_kmeans), 3))

# 12. PCA for Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
centroids_pca = pca.transform(kmeans.cluster_centers_)

# 13. Plot Clusters
for i in range(3):
    plt.scatter(
        X_pca[y_kmeans == i, 0],
        X_pca[y_kmeans == i, 1],
        label="Cluster " + str(i + 1)
    )

plt.scatter(
    centroids_pca[:, 0],
    centroids_pca[:, 1],
    marker="X",
    s=200,
    color="black",
    label="Centroids"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering")
plt.legend()
plt.grid()
plt.show()

# 14. Predict Cluster for New Country
new_data = pd.DataFrame([[
    10.0, 50.0, 8.0, 55.0, 30000,
    3.0, 78.0, 2.0, 20000
]], columns=X.columns)

new_data_scaled = scaler.transform(new_data)
prediction = kmeans.predict(new_data_scaled)

print("\nNew Country belongs to Cluster:", prediction[0] + 1)
