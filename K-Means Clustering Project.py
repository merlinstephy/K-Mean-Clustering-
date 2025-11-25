import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

# 1. Generate synthetic data

X, y_true = make_blobs(n_samples=500, centers=4, cluster_std=1.2, random_state=42)


# 2. K-Means from scratch

class KMeansScratch:
    def __init__(self, k, max_iters=100, init='random', tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.init = init
        self.tol = tol

    def initialize_centroids(self, X):
        if self.init == 'random':
            idx = np.random.choice(len(X), self.k, replace=False)
            return X[idx]
        else:
            raise ValueError('Unknown initialization method')

    def compute_clusters(self, X, centroids):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        return np.argmin(distances, axis=1)

    def update_centroids(self, X, labels):
        return np.array([X[labels == i].mean(axis=0) for i in range(self.k)])

    def fit(self, X):
        self.centroids = self.initialize_centroids(X)

        for _ in range(self.max_iters):
            labels = self.compute_clusters(X, self.centroids)
            new_centroids = self.update_centroids(X, labels)

            if np.linalg.norm(self.centroids - new_centroids) < self.tol:
                break
            self.centroids = new_centroids

        self.labels_ = labels
        return self


# 3. Elbow Method to find optimal number of K

inertias = []
K_values = range(2, 10)

for k in K_values:
    km = KMeansScratch(k=k)
    km.fit(X)
    inertia = np.sum((X - km.centroids[km.labels_])**2)
    inertias.append(inertia)

plt.figure(figsize=(8,5))
plt.plot(K_values, inertias, marker='o')
plt.title('Elbow Method')
plt.xlabel('K')
plt.ylabel('Inertia')
plt.show()


# 4. Silhouette Analysis for optimal cluster choice

silhouette_scores = []

for k in K_values:
    km = KMeansScratch(k=k)
    km.fit(X)
    score = silhouette_score(X, km.labels_)
    silhouette_scores.append(score)

plt.figure(figsize=(8,5))
plt.plot(K_values, silhouette_scores, marker='o')
plt.title('Silhouette Analysis')
plt.xlabel('K')
plt.ylabel('Silhouette Score')
plt.show()


# 5. Final K selection (example: choose best silhouette)

best_k = K_values[np.argmax(silhouette_scores)]
print("Best K =", best_k)

# Fit final model
final_km = KMeansScratch(k=best_k)
final_km.fit(X)


# 6. Visualize final clustering

plt.figure(figsize=(7,7))
for i in range(best_k):
    plt.scatter(X[final_km.labels_ == i][:,0], X[final_km.labels_ == i][:,1], s=30)
plt.scatter(final_km.centroids[:,0], final_km.centroids[:,1], s=200, marker='X')
plt.title(f'Final K-Means Clustering (k={best_k})')
plt.show()


# 7. Interpretation summary

print("Interpretation:")
print("- Initialization affects convergence and final centroids.")
print("- K selection via Silhouette/Elbow influences cluster separation quality.")
print("- Higher silhouette score indicates better-defined clusters.")
