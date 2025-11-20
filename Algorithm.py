import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
from sklearn.datasets import make_blobs # to create data set using make_blobs

# getting sample data 
X, y = make_blobs(
    n_samples=500,
    n_features=2,
    centers=3,
    random_state=17
)

k = 3
np.random.seed(17) # fixes the random generator’s starting state

def distance(p1, p2):
    """Euclidean distance between two points."""
    return np.sqrt(np.sum((p1 - p2) ** 2))

def optimized_centroids(X, k):
    """k-means++ style initialization for an optimized performance of this algorithm"""
    n_samples = X.shape[0]

    # pick the first centroid randomly
    centroids = []
    first_idx = np.random.randint(n_samples)
    centroids.append(X[first_idx])

    # pick remaining k - 1 centroids
    for _ in range(1, k):
        # squared distance to nearest centroid for each point
        dist_sq = np.array([
            min(distance(x, c) ** 2 for c in centroids)
            for x in X
        ])

        # probability distribution proportional to dist^2
        probs = dist_sq / dist_sq.sum()

        # randomly choose next centroid according to probs
        next_idx = np.random.choice(n_samples, p=probs)
        centroids.append(X[next_idx])

    return np.array(centroids)


def assign_clusters(X, clusters):
    """Assign each point in X to the nearest cluster center."""
    # clear previous assignments
    for i in clusters:
        clusters[i]["points"] = []

    for idx in range(X.shape[0]):
        x_i = X[idx]
        dists = []

        for j in clusters:
            d = distance(x_i, clusters[j]["center"])
            dists.append(d)

        best_cluster = int(np.argmin(dists))
        clusters[best_cluster]["points"].append(x_i)

    return clusters

def update_clusters(clusters):
    """Update each cluster center to the mean of its assigned points."""
    for i in clusters:
        pts = np.array(clusters[i]["points"])
        if pts.shape[0] > 0:
            clusters[i]["center"] = pts.mean(axis=0)
    return clusters

def predict_labels(X, clusters):
    """Return the cluster index for each point in X."""
    labels = []
    for idx in range(X.shape[0]):
        x_i = X[idx]
        dists = []
        for j in clusters:
            dists.append(distance(x_i, clusters[j]["center"]))
        labels.append(int(np.argmin(dists)))
    return np.array(labels)

init_centers = optimized_centroids(X, k) # initial clusters with k-means++

clusters = {}
for idx in range(k):
    clusters[idx] = {
        "center": init_centers[idx],
        "points": []
    }

max_iters = 25
for _ in range(max_iters):
    # keep a copy of current centers for convergence check
    old_centers = np.array([clusters[i]["center"] for i in clusters])

    clusters = assign_clusters(X, clusters)
    clusters = update_clusters(clusters)

    new_centers = np.array([clusters[i]["center"] for i in clusters])

    # stop if centers barely move
    if np.allclose(old_centers, new_centers):
        break

# plot
labels = predict_labels(X, clusters)

plt.scatter(X[:, 0], X[:, 1], c=labels, alpha=0.7)
for i in clusters:
    c = clusters[i]["center"]
    plt.scatter(c[0], c[1], marker="^", s=200, edgecolor="k")
plt.grid(True)
plt.show()
plt.savefig('kmeans_plot.png')
