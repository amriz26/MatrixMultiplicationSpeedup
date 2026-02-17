"""
Matrix-Matrix Multiplication Speedup: Plain Python vs. PyTorch Vectorized
CSC 671 [01] Assignment 2
Ahmed Mriziq
922746601
"""

import random
import timeit
import torch
import matplotlib.pyplot as plt


# 1. plain python matrix multiplication (loop-based)
def python_matmul(A, B):
    """
    Multiply matrix A (rows_a x m) by matrix B (m x cols_b)
    using plain Python loops. Returns the result as a list of lists.
    """
    rows_a = len(A)
    cols_b = len(B[0])
    m      = len(B)

    # Initialize result matrix with zeros
    C = [[0.0] * cols_b for _ in range(rows_a)]

    for i in range(rows_a):
        for j in range(cols_b):
            total = 0.0
            for k in range(m):
                total += A[i][k] * B[k][j]
            C[i][j] = total

    return C


# 2. experiemtn setup
m_values      = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
TIMEIT_REPS   = 10   # number of repetitions for each timeit call

plain_times      = []
vectorized_times = []

for m in m_values:
    print(f"Running experiment for m = {m} ...")

    # 2a. generate random Python matrices 
    # W: (90, m)  –  X: (m, 110)
    W = [[random.random() for _ in range(m)]   for _ in range(90)]
    X = [[random.random() for _ in range(110)] for _ in range(m)]

    # 2b. convert to torch tensors 
    W_t = torch.tensor(W, dtype=torch.float32)
    X_t = torch.tensor(X, dtype=torch.float32)

    #2c. time plain Python multiplication 
    plain_time = timeit.timeit(
        stmt   = lambda: python_matmul(W, X),
        number = TIMEIT_REPS
    ) / TIMEIT_REPS   # average time per call

    # 2d. time vectorized (torch) multiplication 
    vec_time = timeit.timeit(
        stmt   = lambda: torch.mm(W_t, X_t),
        number = TIMEIT_REPS
    ) / TIMEIT_REPS   # average time per call

    plain_times.append(plain_time)
    vectorized_times.append(vec_time)

    print(f"  Plain Python : {plain_time:.6f} s")
    print(f"  Vectorized   : {vec_time:.6f} s")
    print(f"  Speedup ratio: {plain_time / vec_time:.2f}x\n")


# 3. compute speedup ratioss
speedup_ratios = [p / v for p, v in zip(plain_times, vectorized_times)]

# 4. plot results

plt.figure(figsize=(9, 5))
plt.plot(m_values, speedup_ratios, marker='o', linewidth=2,
         color='steelblue', markersize=7, markerfacecolor='white',
         markeredgewidth=2)

plt.xlabel("m  (shared inner dimension)", fontsize=13)
plt.ylabel("Speedup  (plain time / vectorized time)", fontsize=13)
plt.title("Matrix Multiplication Speedup: Plain Python vs. PyTorch Vectorized",
          fontsize=13, fontweight='bold')

plt.xticks(m_values)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

plt.savefig("speedup_plot.png", dpi=150)
plt.show()
print("Plot saved to speedup_plot.png")