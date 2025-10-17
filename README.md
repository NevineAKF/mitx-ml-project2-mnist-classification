# mitx-ml-project2-mnist-classification
Implementation of MITx 6.86x Machine Learning Project 2 - Multiclass classification on MNIST using Linear Regression, SVM, Softmax, PCA, and Kernel Methods.



Multiclass Classification on MNIST with Linear Models, PCA, and Kernels

This project explores classic and kernelized linear methods for image classification on the MNIST handwritten digits dataset. We walk from raw pixels to PCA embeddings, train softmax (multinomial logistic regression) and SVMs (linear, polynomial, and RBF), and compare generalization on a held-out test set. Along the way we implement core kernels from scratch and use scikit-learn baselines for verification.

Highlights

✅ End-to-end pipeline from data loading → preprocessing → dimensionality reduction → model training → evaluation.

✅ PCA compressions (18-D and 10-D) to illustrate the bias–variance trade-off and speedups.

✅ Custom implementations of polynomial and RBF kernels + theory notes (margin, hinge loss, regularization).

✅ scikit-learn SVM baselines with controlled seeds for reproducibility.

✅ Clear comparison of error rates across features and kernels.

Repository Structure
.
├── data/                         # (Optional) Local cache or pointers to MNIST
├── notebooks/                    # EDA and experiment notebooks
│   ├── 01_pca_exploration.ipynb
│   ├── 02_linear_softmax.ipynb
│   ├── 03_svm_linear_poly_rbf.ipynb
│   └── 04_kernel_sanity_checks.ipynb
├── src/
│   ├── datasets.py               # MNIST loading helpers
│   ├── features.py               # PCA utilities, scaling
│   ├── kernels.py                # polynomial_kernel, rbf_kernel (from scratch)
│   ├── models.py                 # wrappers for softmax + sklearn SVMs
│   └── train_eval.py             # training loops, metrics, plots
├── results/
│   ├── metrics.json              # aggregated results
│   └── figures/                  # confusion matrices / PCA variance plots
├── requirements.txt
└── README.md


If your actual filenames differ, keep the section titles but adjust paths.

Environment & Setup

Python: 3.9+
Key packages: numpy, scipy, scikit-learn, matplotlib, pandas, tqdm, jupyter

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate         # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# (Optional) start notebooks
jupyter lab


If you don’t have a requirements.txt yet:

numpy
scipy
pandas
matplotlib
tqdm
scikit-learn
jupyter

Data

We use the MNIST 28×28 grayscale digits (60k train, 10k test). You can:

Let sklearn.datasets.fetch_openml('mnist_784') download it automatically, or

Place train/test splits under data/ and point the loader there.

All experiments standardize inputs with per-feature z-scoring unless otherwise noted.

Methods
1) Dimensionality Reduction: PCA

Compute PCA on the training set only; transform train/test with the learned components.

Track explained variance and choose 18-D and 10-D projections (per assignment spec).

Why PCA here?

Speed (especially for kernels).

Denoising + better conditioning for linear models.

2) Linear Softmax (Multinomial Logistic Regression)

Baseline classifier on:

Raw 784-D pixels.

PCA-18D and PCA-10D features.

L2 regularization; tuned by small grid or default to moderate regularization.

Report accuracy and confusion matrix.

3) SVMs

Linear SVM (hinge loss + L2 reg): evaluates separability of the feature spaces.

Polynomial SVM (degree=3):

scikit-learn: SVC(kernel='poly', degree=3, random_state=0)

From scratch: implement polynomial_kernel(X, Y, c, p) and pass as a callable kernel where useful.

Expect improvement on PCA-10D over raw linear due to non-linear decision boundaries.

RBF SVM:

scikit-learn: SVC(kernel='rbf', random_state=0) with reasonable C and gamma (start from defaults, small grid if time permits).

From scratch: implement rbf_kernel(X, Y, gamma) (pairwise squared distances and exponentiation).

Typically achieves the best performance among the tested models.

4) Kernel Implementations (from scratch)
# src/kernels.py
def polynomial_kernel(X, Y, c=1.0, p=3):
    # K(x, y) = ( <x, y> + c )^p
    return (X @ Y.T + c) ** p

def rbf_kernel(X, Y, gamma):
    # K(x, y) = exp( -gamma * ||x - y||^2 )
    # Efficient: ‖x−y‖² = ‖x‖² + ‖y‖² − 2x·y
    X2 = (X**2).sum(axis=1, keepdims=True)
    Y2 = (Y**2).sum(axis=1, keepdims=True).T
    sq_dists = X2 + Y2 - 2 * (X @ Y.T)
    return np.exp(-gamma * sq_dists)

How to Reproduce
Quick script run
# Train/evaluate on PCA-10D with cubic polynomial SVM
python -m src.train_eval --features pca10 \
    --model svm_poly --degree 3 --random_state 0

# Train/evaluate on PCA-10D with RBF SVM
python -m src.train_eval --features pca10 \
    --model svm_rbf --random_state 0

Notebooks

notebooks/01_pca_exploration.ipynb: explained variance, reconstructions, choice of dimensionalities.

notebooks/02_linear_softmax.ipynb: softmax on raw vs PCA features.

notebooks/03_svm_linear_poly_rbf.ipynb: all SVM variants; confusion matrices; hyperparameter notes.

notebooks/04_kernel_sanity_checks.ipynb: validates custom polynomial_kernel/rbf_kernel against scikit-learn.

Results

Fill in your measured numbers; below are the expected ballparks from the assignment prompt and typical runs.

Features	Model	Test Error (≈)
Raw 784-D	Linear Softmax	~0.08–0.10
PCA-18D	Linear Softmax	~0.07–0.09
PCA-10D	Linear Softmax	~0.08–0.10
PCA-18D	Linear SVM	~0.07–0.09
PCA-10D	SVM (poly, degree=3)	~0.06
PCA-10D	SVM (RBF)	~0.05

Your exact numbers will vary with C, gamma, and PCA randomness; we fix random_state=0 for comparability.

Confusion matrices and per-class errors are saved in results/figures/.

Implementation Notes & Lessons

Margins & Regularization: We connect geometric margin (∝ 1/‖θ‖) to L2 regularization; larger λ (smaller C) encourages wider margins but risks underfitting.

Hinge Loss: max(0, 1 − y f(x)) focuses learning on points that are inside the margin or misclassified.

Kernels: Avoid explicit cubic feature explosion by using kernel trick. For RBF, computing pairwise squared distances efficiently is crucial.

PCA: Helpful both for speed and generalization. Even 10 dimensions retain surprisingly strong signal for digits.

Reproducibility: We lock random seeds and keep train/validation/test separation clean.

How to Cite / Acknowledge

Dataset: MNIST (LeCun et al.).

Libraries: scikit-learn, numpy, scipy, matplotlib, jupyter.

Theory: standard SVM/hinge loss/PCA references; course notes on kernel methods and large-margin classifiers.

Next Steps

Hyperparameter sweeps (grid or Bayesian) for (C, gamma) with K-fold CV.

Try polynomial degrees other than 3; compare c offsets.

Test alternative dimensionality reductions (e.g., whitened PCA, t-SNE/UMAP for visualization).

Lightweight CNN baseline for perspective.

License

Choose one and add it to the repo:

MIT (permissive), Apache-2.0, or GPL-3.0 depending on your needs.

Maintainer

Author: Nevine (GitHub: NevineAKF)

For questions/bugs: please open a GitHub Issue with steps to reproduce and your environment details.
