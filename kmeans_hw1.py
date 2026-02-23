import sys
import math


class KMeans:
    def __init__(self, k, max_iter=200):
        self.k = k
        self.max_iter = max_iter
        self.epsilon = 0.001
        self.centroids = []

    def fit(self, data):
        # Initialize centroids with the first k points
        self.centroids = data[:self.k]
        for iter in range(self.max_iter):
            clusters = self.assign_clusters(data)
            new_centroids = self.calculate_centroids(clusters)
            if self.is_converged(self.centroids, new_centroids):
                break
            self.centroids = new_centroids
        return self.centroids

    def assign_clusters(self, data):
        clusters = [[] for cnt in range(self.k)]
        for point in data:
            closest_centroid_idx = min(range(self.k), key=lambda i: self.euclidean_distance(point, self.centroids[i]))
            clusters[closest_centroid_idx].append(point)
        return clusters

    def calculate_centroids(self, clusters):
        return [self.mean(cluster) for cluster in clusters]

    def is_converged(self, old_centroids, new_centroids):
        for i in range(self.k):
            if self.euclidean_distance(old_centroids[i], new_centroids[i]) >= self.epsilon:
                return False
        return True

    def euclidean_distance(self, point1, point2):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(point1, point2)))

    def mean(self, cluster):
        if not cluster:
            return [0] * len(self.centroids[0])

        return [sum(dim) / len(cluster) for dim in zip(*cluster)]


def read_data(file_name):
    with open(file_name, 'r') as text_file:
        lines = text_file.readlines()
    return [[float(x) for x in line.strip().split(",") if x] for line in lines if line.strip()]

def validate_and_convert(k):
    if isinstance(k, float) and k.is_integer():
        return int(k)
    elif isinstance(k, int):
        return k
    else:
        print("Invalid number of clusters!")
        return exit()

def main():
    if len(sys.argv) < 3 or len(sys.argv) > 4:
        print("An Error Has Occurred")
        exit()

    k = validate_and_convert(float(sys.argv[1]))
    if len(sys.argv) == 4:
        max_iter = validate_and_convert(float(sys.argv[2]))
        file_name = sys.argv[3]
    else:
        max_iter = 200
        file_name = sys.argv[2]

    data = read_data(file_name)
    if k < 1 or k >= len(data):
        print("Invalid number of clusters!")
        exit()

    if max_iter < 1 or max_iter > 1000:
        print("Invalid maximum iteration!")
        exit()

    kmeans = KMeans(k, max_iter)
    centroids = kmeans.fit(data)
    for centroid in centroids:
        print(",".join(format(num, '.4f') for num in centroid))


if __name__ == "__main__":
    main()