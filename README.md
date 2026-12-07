# Low-Rank Neural Weight Analysis via Singular Value Decomposition (SVD)

An empirical study of spectral decay, low-rank matrix approximation, and functional robustness in neural network weight matrices.

## Mathematical Motivation

In mechanistic interpretability and model compression, trained neural network weight matrices $W \in \mathbb{R}^{m \times n}$ frequently exhibit rapid singular value decay—meaning most learned behavior resides in a low-dimensional subspace.

Using Singular Value Decomposition, any weight matrix $W$ factors into:

$$W = U \Sigma V^T = \sum_{i=1}^{r} \sigma_i u_i v_i^T$$

By the **Eckart–Young–Mirsky theorem**, the optimal rank-$k$ approximation $W_k$ minimizing the Frobenius norm $\|W - W_k\|_F$ is obtained by retaining only the top $k$ singular values:

$$W_k = \sum_{i=1}^{k} \sigma_i u_i v_i^T$$

This repository measures how truncating $W$ to rank $k$ impacts downstream classification accuracy relative to matrix approximation error.

## Key Findings

Running `svd_experiment.py` on a 2-layer MLP (`64 -> 64 -> 10`) trained on the UCI handwritten digits dataset produces:

| Retained Rank ($k$) | Parameter Retention | Relative Frobenius Error | Test Accuracy |
| :--- | :--- | :--- | :--- |
| **1** | 1.6% | 0.896 | ~22% |
| **8** | 12.5% | 0.485 | ~91% |
| **16** | 25.0% | 0.251 | ~96% |
| **64 (Full)** | 100.0% | 0.000 | ~97% |

* **Low-Rank Subspace Concentration:** Retaining just the top **16 out of 64 singular directions** recovers nearly full baseline accuracy (~96% vs. ~97%), demonstrating strong spectral redundancy in learned representations.

![SVD Truncation Analysis](results/svd_truncation_analysis.png)

## Quickstart

```bash
git clone [https://github.com/YOUR_USERNAME/svd-neural-weight-analysis.git](https://github.com/YOUR_USERNAME/svd-neural-weight-analysis.git)
cd svd-neural-weight-analysis
pip install -r requirements.txt
python svd_experiment.py