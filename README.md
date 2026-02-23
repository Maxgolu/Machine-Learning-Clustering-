# SymNMF & K-Means Clustering Algorithm

## Overview
This project implements and compares two machine learning clustering algorithms: **Symmetric Non-negative Matrix Factorization (SymNMF)** and **K-Means**. 

To achieve optimal performance, the core mathematical operations and matrix calculations of the SymNMF algorithm were implemented in **C**. A custom **Python C-API** wrapper was built to expose these highly optimized C functions to Python, allowing for a seamless integration between Python's data manipulation capabilities and C's execution speed.

The project also includes a comparative analysis tool that evaluates the clustering quality of both algorithms using the **Silhouette Score** from `scikit-learn`.

## Features
* **Custom C-API Extension:** Bridges C and Python, allowing Python scripts to directly call C functions for heavy matrix computations.
* **SymNMF Implementation:** Calculates the Similarity Matrix, Diagonal Degree Matrix, Normalized Similarity Matrix, and performs iterative matrix factorization.
* **K-Means Implementation:** A robust Python implementation of the classic K-Means clustering algorithm.
* **Performance Analysis:** Automatically compares the results of SymNMF and K-Means using the Silhouette score.

## Technologies Used
* **Languages:** C, Python
* **Libraries:** NumPy, scikit-learn (`sklearn.metrics`)
* **Build Tools:** `gcc`, `Makefile`, Python `setuptools` (`setup.py`)

## Project Structure
* `symnmf.c` / `symnmf.h`: Core C implementation of the SymNMF algorithm.
* `symnmfmodule.c`: The Python C-API wrapper.
* `symnmf.py`: Python interface to run the SymNMF algorithm.
* `kmeans_hw1.py`: Python implementation of the K-Means algorithm.
* `analysis.py`: Script to run both algorithms and compare their Silhouette scores.
* `setup.py` / `Makefile`: Build scripts for compiling the C extension and the standalone C executable.

## Installation & Setup
To run this project, you need to compile the C extension so it can be used by Python.

1. **Clone the repository:**
   ```bash
  git clone https://github.com/Maxgolu/SymNMF-Clustering-Algorithm.git 
   cd SymNMF-Clustering-Algorithm
   ```
   
2. **Compile the Python C-Extension:**
```
python3 setup.py build_ext --inplace
```

3. **(Optional) Compile the standalone C executable:**
```
make
```

**Usage**

1. **Comparative Analysis**
To compare the clustering performance (Silhouette score) of SymNMF and K-Means on a given dataset:
```
python3 analysis.py <k> <file_name>
```
k: Number of clusters.
file_name: Path to the dataset (.txt or .csv format).

2. **Running SymNMF Directly**
To run specific steps of the SymNMF algorithm via Python:
```
python3 symnmf.py <k> <goal> <file_name>
```
goal can be one of the following:
symnmf: Perform the full SymNMF and output the final H matrix.
sym: Calculate and output the Similarity Matrix.
ddg: Calculate and output the Diagonal Degree Matrix.
norm: Calculate and output the Normalized Similarity Matrix.

3. **Running the C Executable**
To run the C program directly for matrix calculations:
```
./symnmf <goal> <file_name>
```
