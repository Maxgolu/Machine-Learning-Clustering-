import sys
import numpy as np
from sklearn.metrics import silhouette_score
from kmeans_hw1 import KMeans, read_data
import symnmf

# Set random seed for reproducibility
np.random.seed(1234)

def initialize_H(n, k, avg):
    """Initializes matrix H with values in [0, 2 * sqrt(avg / k)] for SymNMF."""
    upper_bound = 2 * np.sqrt(avg / k)
    return np.random.uniform(0, upper_bound, size=(n, k)).astype(np.float32)

def assign_clusters(H):
    """Assigns each data point to the cluster with the highest score in H."""
    labels = np.argmax(H, axis=1)
    return labels

def compute_silhouette_score(data, labels):
    """Computes the silhouette score for the given data and cluster labels."""
    score = silhouette_score(data, labels)
    return score

def symnmf_clustering(data, k):
    """Performs SymNMF clustering and returns cluster assignments and silhouette score."""
    # Handle the case of single-column data
    if data.ndim == 1:
        data = data[:, np.newaxis]  # Reshape to (n, 1) if it's a single-column vector

    n, dim = data.shape
    try:    
        W = symnmf.norm(data.tolist())
        avg_W = np.mean(W)
        H_init = initialize_H(n, k, avg_W)
    
        # Run the SymNMF algorithm and obtain the final H matrix
        H_final = np.array(symnmf.run_symnmf(W, H_init.tolist(), n, k))
    
        # Assign clusters based on the highest values in each row of H_final
        labels = assign_clusters(H_final)
    
        # Compute silhouette score for the SymNMF cluster labels
        score = compute_silhouette_score(data, labels)
        return score
    except Exception as e:
        print(f"An Error Has Occurred in SymNMF clustering: {e}")
        sys.exit(1)


def kmeans_clustering(data, k):
    """Performs KMeans clustering and returns cluster assignments and silhouette score."""
    # Handle the case of single-column data
    if data.ndim == 1:
        data = data[:, np.newaxis]  # Reshape to (n, 1) if it's a single-column vector
    
    kmeans = KMeans(k)
    centroids = kmeans.fit(data)
    
    labels = np.array([np.argmin([kmeans.euclidean_distance(point, centroid) for centroid in centroids]) for point in data])
    
    score = compute_silhouette_score(data, labels)
    return score

def main():
    if len(sys.argv) != 3:
        print("An Error Has Occurred - Invalid argument count")
        sys.exit(1)

    # Parse arguments
    k = int(sys.argv[1])
    file_name = sys.argv[2]

    # Load data
    data = np.array(read_data(file_name))

    # Handle the case of single-column data
    if data.ndim == 1:
        data = data[:, np.newaxis]  # Reshape to (n, 1) if it's a single-column vector

    # SymNMF clustering and silhouette score
    try:
        nmf_score = symnmf_clustering(data, k)
        print(f"nmf: {nmf_score:.4f}")
    except Exception as e:
        print(f"An Error Has Occurred in SymNMF clustering: {e}")
        sys.exit(1)

    # KMeans clustering and silhouette score
    try:
        kmeans_score = kmeans_clustering(data, k)
        print(f"kmeans: {kmeans_score:.4f}")
    except Exception as e:
        print(f"An Error Has Occurred in KMeans clustering: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
