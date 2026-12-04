import math
import time
import numpy as np
from PIL import Image

# Implementation of K-Means and K-Means++ clustering that is applied to image color  quantization (image compression)

# Load an image and return it as a NumPy RGB array
def load_image(path, max_size=500):
    img = Image.open(path).convert("RGB")
    # Image needs to be within a limited size
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size)) # if not it's scaled
    return np.array(img, dtype=np.uint8)

# Save RGB array as an image file
def save_image(pixels, path):
    out = np.clip(np.round(pixels), 0, 255).astype(np.uint8)
    Image.fromarray(out).save(path)

# Unsupervised K-Means clustering using Lloyd's algorithm
# Random - picks K different points of data at random
# kmeans++ - picks initial central points (centroids) of clusters probabilistically to spread them
class KMeans:


    def __init__(self, k=8, init="kmeans++", max_iter=100, tol=0.5, seed=42):
        self.k = k  # number of clusters (palette colors)
        self.init = init  # whether running random or kmeans++
        self.max_iter = max_iter # a cap on possible Lloyd iterations if centroids fluctuate
        self.tol = tol # stops early in case the largest movement of a centroid goes below this threshold
        self.seed = seed # random seed for if experiments repeat

        self.centroids = None # final (K, D) array of the centers of clusters
        self.labels = None # Final array that maps each point to a cluster index [0, K - 1]
        self.sse_history = [] # sum of errors encountered on each iterration
        self.iterations = 0 # total iterations before stopping
        self.runtime = 0.0 # runtime (in seconds)
        self.empty_clusters = 0 # count of empty cluster recoveries

    # Select the K starting centroid before interation starts
    def _init_centroids(self, data, rng):
        n_samples = len(data)

        # 1st strategy is the random initialization (Forgy method)
        # it picks K unique pixels at random
        if self.init == "random":
            indices = rng.choice(n_samples, size=self.k, replace=False)
            return data[indices].copy()

        # 2nd strat is K-Means++ initialization
        # Starts by picking the first centroid at random from the data
        centroids = [data[rng.integers(0, n_samples)].copy()]
        # then picks each next one with probability that is proportional to D(x)^2
        # D(x) is the distance of a pixel to the nearest centroid
        # that's done to have more chance of choosing a point in color space that is far away
        for _ in range(1, self.k):
            min_sq_dist = np.full(n_samples, np.inf)

            # Find each pixel's distance to the closest existing centroid
            for c in centroids:
                dist = np.sum((data - c) ** 2, axis=1)
                min_sq_dist = np.minimum(min_sq_dist, dist)

            total = np.sum(min_sq_dist)

            # Case where all pixels match chosen centroids
            if total == 0:
                next_idx = rng.integers(0, n_samples)
            else:
                probs = min_sq_dist / total
                next_idx = rng.choice(n_samples, p=probs)
            centroids.append(data[next_idx].copy())

        return np.array(centroids, dtype=np.float64)

    # Run Lloyd's K-Means algorithm on a 2D array of shape (N, D)
    # where N = height * width and D = 3 (R, G, B)
    def fit(self, data):

        data = np.asarray(data, dtype=np.float64)
        rng = np.random.default_rng(self.seed)

        start_time = time.time()
        centroids = self._init_centroids(data, rng)
        self.sse_history = []
        self.empty_clusters = 0

        for step in range(1, self.max_iter + 1):
            # Step 1 is to assign every pixel to the closest centroid
            # the minimum squared distance gives the exact same nearest centroid
            distances = np.empty((len(data), self.k), dtype=np.float64)
            for j in range(self.k):
                # subtract the centroid from all pixel simultaneously
                distances[:, j] = np.sum((data - centroids[j]) ** 2, axis=1)

            # for each pixel row, find dhe column index j with the smallest distance
            labels = np.argmin(distances, axis=1)

            # SSE (Sum of Squared Errors) is the sum of squared distances from each pixel to the centroid
            # it's assigned to, The lower the SSE -> the more accurate the clusters
            sse = float(np.sum(distances[np.arange(len(data)), labels]))
            self.sse_history.append(sse)

            # Step 2 is to move each centroid to the average of its assigned pixels
            new_centroids = np.empty_like(centroids)
            for j in range(self.k):
                # Only select the pixels that currently belong to j cluster
                cluster_points = data[labels == j]
                if len(cluster_points) > 0:
                    # Average the RGB for all pixels in j cluster
                    new_centroids[j] = np.mean(cluster_points, axis=0)
                else:
                    # If a cluster is empty at the end, it gets seeded at a random pixel
                    self.empty_clusters += 1
                    new_centroids[j] = data[rng.integers(0, len(data))]

            # Step 3 is measuring how far the centroids moved
            # The Euclidean distance of each centroid's shift is computer and the max is taken
            shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))
            centroids = new_centroids
            self.iterations = step

            # if centroids have stopped moving, break
            if shift < self.tol:
                break

        self.runtime = time.time() - start_time
        self.centroids = centroids
        self.labels = labels
        return self

# Compress an image (of RGB colors) by quantizing its colors down to K learned centroids
def compress_image(img, k=8, init="kmeans++", seed=42):
    h, w, _ = img.shape

    # the 2D grid of pixels gets flattened into a 1D list of RGB vectors (height*width, 3 (rgb's))
    pixels = img.reshape(-1, 3)

    # Fit K-Means to find the K best representative colors
    model = KMeans(k=k, init=init, seed=seed)
    model.fit(pixels)

    # learned centroids are rounded bakck into valid RGB colors
    palette = np.clip(np.round(model.centroids), 0, 255).astype(np.uint8)

    # finally replace every pixel's original color with the color from its assigned cluster' centroid and then reshape back to original image
    compressed = palette[model.labels].reshape(h, w, 3)
    return compressed, model # tuple of compressed image and fitted model

# Compute Mean Squared Error between original and compressed images
# - this is a number averaged from all pixels and all 3 color channels. The lower this number - the higher consistency
def compute_mse(original, compressed):
    diff = original.astype(np.float64) - compressed.astype(np.float64)
    return float(np.mean(diff ** 2))

# Compute the Peak Signal to Noise Ratio from Mean Squared Error
# Formula is PSNR = 10 * log10(MAX_PIXEL^2 / MSE), where MAX_PIXEL is 255
# the higher this number is, the better the visual reconstruction quality
def compute_psnr(mse):
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)

# Find the theoretical compression ratio:
# Uncompressed 24-bit RGB - every pixel stores 3 bytes (24 bits)
# Palette-indexed storage - each pixel stores only its cluster id, needing the ceiling of (log2(K)) bits and the the K-color palette lookup table has an overhead of K*24 bits.
def compression_ratio(height, width, k):
    bits_per_pixel = max(1, math.ceil(math.log2(max(k, 2))))
    raw_bits = height * width * 24
    compressed_bits = height * width * bits_per_pixel + k * 24
    return raw_bits / compressed_bits

# ^^^ example: K = 8 -> 3 bits/pixel -> 24 /3 = ~8.0x reduction