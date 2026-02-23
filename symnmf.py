import sys
import numpy as np
import symnmf  # Import the C extension for symNMF

np.random.seed(1234)  # Set random seed for reproducibility

def initialize_H(n, k, avg):
    upper_bound = 2 * np.sqrt(avg / k)
    return np.random.uniform(0, upper_bound, size=(n, k)).astype(np.float32)

def load_data(file_name):
    try:
        data = np.loadtxt(file_name, delimiter=",", dtype=np.float32)
        if data.size == 0:
            raise ValueError("The file is empty.")
    except Exception as e:
        print(f"An Error Has Occurred: {e}")
        sys.exit(1)
    return data

def print_matrix(matrix):
    for row in matrix:
        print(",".join(f"{val:.4f}" for val in row))

def run_goal(goal, X, n, k):
    try:
        if goal == "symnmf":
            W = symnmf.norm(X.tolist())
            H_init = initialize_H(n, k, np.mean(W))
            H_final = np.array(symnmf.run_symnmf(W, H_init.tolist(), n, k))
            print_matrix(H_final)
        elif goal == "sym":
            print_matrix(symnmf.sym(X.tolist()))
        elif goal == "ddg":
            print_matrix(symnmf.ddg(X.tolist()))
        elif goal == "norm":
            print_matrix(symnmf.norm(X.tolist()))
        else:
            raise ValueError("Invalid goal")
    except Exception as e:
        print(f"An Error Has Occurred in {goal}: {e}")
        sys.exit(1)

def main():
    if len(sys.argv) != 4:
        print("An Error Has Occurred")
        sys.exit(1)

    k, goal, file_name = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    X = load_data(file_name)
    X = X[:, np.newaxis] if X.ndim == 1 else X
    n, dim = X.shape

    if k >= n:
        print("An Error Has Occurred - k must be less than n")
        sys.exit(1)

    run_goal(goal, X, n, k)

if __name__ == "__main__":
    main()
