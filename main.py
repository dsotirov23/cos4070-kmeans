import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg") # this is a backend of Matplotlib that saves plots to PNG files
import matplotlib.pyplot as plt

from kmeans import (
    load_image,
    save_image,
    compress_image,
    compute_mse,
    compute_psnr,
    compression_ratio,
)

# main.py is the file that runs the K-Means algorithms - it does two main things
# Runs an experiment of K-sweep and Elbow curve for 3 test images and another one for Random vs
# K-Means++ initialization for 5 random seed, while saving all compressed images and charts from Matplotlib

# The other thing done here is single-imagee compression (image path + K) - that compresses an image down to
# K colors and prints its quality metrics

# where all output from the tests gets saved
OUTPUT_DIR = "outputs"

# Compresses a single image to K colors, saving the result and printing the stats
def run_single(image_path, k, init="kmeans++"):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load photo, resize and run K-Means
    img = load_image(image_path)
    compressed, model = compress_image(img, k=k, init=init, seed=42)

    # Evaluate the visual distortion and potential space savings
    mse = compute_mse(img, compressed)
    psnr = compute_psnr(mse)
    ratio = compression_ratio(img.shape[0], img.shape[1], k)

    # Builds the file of the images
    name = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(OUTPUT_DIR, f"{name}_k{k}_{init}.png")
    save_image(compressed, out_path)

    print(f"Saved {out_path}")
    print(f"K={k} | init={init} | iters={model.iterations} | time={model.runtime:.2f}s | "
          f"MSE={mse:.1f} | PSNR={psnr:.2f} dB | ratio={ratio:.2f}x")

# Execute both the project experiments on the 3 test images
def run_experiments():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    test_images = {
        "landscape": "images/landscape.jpg",
        "colorful": "images/colorful.jpg",
        "portrait": "images/portrait.jpg",
    }

    # First experiment - compression quality vs number of colors (k)
    ks = [2, 4, 8, 16, 32]
    elbow_data = {} # maps the image name to list of final SSE values for each K

    print("=== Experiment 1: Compression Quality vs. K (K-Means++) ===")
    for name, path in test_images.items():
        img = load_image(path)
        h, w, _ = img.shape
        print(f"\nImage: {name} ({w}x{h})")
        sses = []

        for k in ks:
            #  Use the same seed for all K values for comparisons
            compressed, model = compress_image(img, k=k, init="kmeans++", seed=42)
            mse = compute_mse(img, compressed)
            psnr = compute_psnr(mse)
            ratio = compression_ratio(h, w, k)

            # save the final SSE for the elbow chart
            sses.append(model.sse_history[-1])

            # Save the compressed images
            out_path = os.path.join(OUTPUT_DIR, f"{name}_k{k}.png")
            save_image(compressed, out_path)

            print(f"  K={k:2d} | MSE={mse:6.1f} | PSNR={psnr:5.2f} dB | "
                  f"Ratio={ratio:4.1f}x | Iters={model.iterations:2d} | Time={model.runtime:.2f}s")

        elbow_data[name] = sses

    # Build a chart showing the Elbow curve that displays how SSE drops as K increases
    plt.figure()
    for name, sses in elbow_data.items():
        plt.plot(ks, [s / 1e6 for s in sses], marker="o", label=name)
    plt.title("Elbow Method: Final SSE vs. Number of Colors (K)")
    plt.xlabel("K (Number of Clusters)")
    plt.ylabel("Final SSE (millions)")
    plt.xticks(ks)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "elbow_curve.png"))
    plt.close()

    # Second experiment is random initialization vs K-Means++ (Multi-Seed Comparison)
    # K-Means differs depending on centroid starts, so a run can be lucky or unlucky. 5 random seeds are tested on
    # colorful.jpg at K=16 to compare the stats
    print("\n=== Experiment 2: Random Init vs. K-Means++ (colorful.jpg, K=16, 5 seeds) ===")
    colorful = load_image(test_images["colorful"])
    seeds = [1, 2, 3, 4, 5]
    results = {"random": [], "kmeans++": []}

    for method in ["random", "kmeans++"]:
        for seed in seeds:
            compressed, model = compress_image(colorful, k=16, init=method, seed=seed)
            mse = compute_mse(colorful, compressed)
            psnr = compute_psnr(mse)

            # Store the final SSE, iterations, the PSNR, empty cluster occurrences and the SSE full history
            results[method].append((model.sse_history[-1], model.iterations, psnr, model.empty_clusters, model.sse_history))
            print(f"  {method:8s} (seed={seed}) | SSE={model.sse_history[-1]/1e6:6.2f}M | "
                  f"Iters={model.iterations:2d} | PSNR={psnr:5.2f} dB | Empty={model.empty_clusters}")

        # Summarize the average error, average iterations and total empty clusters
        avg_sse = np.mean([r[0] for r in results[method]]) / 1e6
        avg_iter = np.mean([r[1] for r in results[method]])
        total_empty = sum(r[3] for r in results[method])
        print(f"  -> {method:8s} AVERAGE: SSE={avg_sse:.2f}M, Iters={avg_iter:.1f}, Total empty clusters={total_empty}\n")

    # Iteration by iteration SSE convergence for seed equal to 1 (at index )) to visualize how
    # quickly K-Means++ drops compared to random seeding
    plt.figure()
    rand_hist = [v / 1e6 for v in results["random"][0][4]]
    pp_hist = [v / 1e6 for v in results["kmeans++"][0][4]]
    plt.plot(range(1, len(rand_hist) + 1), rand_hist, marker="o", label="Random Init")
    plt.plot(range(1, len(pp_hist) + 1), pp_hist, marker="s", label="K-Means++")
    plt.title("Convergence: Random Init vs. K-Means++ (colorful.jpg, K=16)")
    plt.xlabel("Iteration")
    plt.ylabel("SSE (millions)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "random_vs_kmeanspp.png"))
    plt.close()

    print("Done! All compressed images and charts saved to outputs/")


if __name__ == "__main__":
    # If an image path and K are provided, run single-image compression, if not run the full experiment pipeline
    if len(sys.argv) >= 3:
        run_single(sys.argv[1], int(sys.argv[2]))
    else:
        run_experiments()