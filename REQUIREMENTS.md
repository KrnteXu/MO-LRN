# MO-LRN Project — Requirements Document

## 1. Project Overview

**Project name:** MO-LRN (Multi-Output Low-Rank Nonstationary Gaussian Process Toolkit)

**Purpose:** This project extends the MOGPTK (Multi-Output Gaussian Process Toolkit) framework with a **Multi-Output Low-Rank Nonstationary (MO-LRN)** kernel and related multi-output GP models. It provides data handling, multi-output models, training, and prediction for multi-channel datasets using Gaussian processes.

**Scope:** The codebase includes the `mogptk` package: data loaders, transformers, dataset handling, GPR backend (kernels, likelihoods, inference), and multiple multi-output models (MOSM, CSM, CONV, SM-LMC, MOHSM, and the project-specific MOLRN).

---

## 2. Functional Requirements

### 2.1 Core Capabilities

| ID | Requirement | Description |
|----|-------------|-------------|
| FR-1 | **Multi-output GP models** | Support training and prediction with MOSM, CSM, CONV, SM-LMC, MOHSM, and MOLRN models. |
| FR-2 | **MOLRN model** | Implement and expose the Multi-Output Low-Rank Nonstationary kernel (real-valued) with configurable mixture components (Q). |
| FR-3 | **DataSet API** | Accept multi-channel data (common or per-channel inputs), build `DataSet`, and attach to a model. |
| FR-4 | **Training** | Train models via L-BFGS or Adam; support optional parameter initialization (e.g. BNSE, LS, SM for MOLRN). |
| FR-5 | **Prediction** | Produce posterior mean and variance (and optional samples) on user-defined prediction ranges. |
| FR-6 | **Data handling** | Load from arrays/CSV/files, apply transformers (e.g. detrend, log), add gaps, and specify prediction ranges. |
| FR-7 | **Visualization** | Plot data, predictions, and losses (e.g. `dataset.plot()`, `model.plot_losses()`). |
| FR-8 | **Persistence** | Save and load trained models (e.g. `model.save()`, `LoadModel()`). |

### 2.2 MOLRN-Specific Behavior

- **FR-M1** MOLRN model must accept `DataSet`, number of components `Q`, inference method (e.g. `Exact`), optional `bsm` flag, and optional mean function.
- **FR-M2** MOLRN must support parameter initialization methods: BNSE, LS, and SM (see `init_parameters(method=..., iters=...)`).
- **FR-M3** Kernel parameters (e.g. `mu1`, `mu2`, `sigma1`, `sigma2`, `rho`, `alpha`) must be initializable and optimizable.

### 2.3 Usability

- **FR-U1** Reproducibility via `torch.manual_seed(seed)`.
- **FR-U2** Optional GPU use when CUDA is available (configurable via `mogptk.gpr.use_cpu()` / `use_gpu()` and precision settings).

---

## 3. Technical Requirements

### 3.1 Runtime Environment

| Item | Requirement |
|------|--------------|
| **Python** | 3.8 or higher (3.10 and 3.12 evidenced by `.pyc` artifacts). |
| **Execution** | Code is run using the **global Python environment** (or an existing virtual environment such as `venv_MOLRN`). No container or mandatory venv is assumed. |

### 3.2 Dependencies (Minimal Set)

The project **directly** depends on the following. The existing `requirements.txt` appears to be a full global `pip freeze`; for a clean environment, only these are strictly necessary:

| Package | Purpose | Notes |
|---------|---------|--------|
| **torch** | GP kernels, optimization, tensor ops, RNG | Core backend. |
| **numpy** | Arrays, numerical ops | Data and kernel inputs. |
| **scipy** | `scipy.stats` (e.g. `qmc`, `gaussian_kde`), `scipy.signal` | GPR and BNSE/spectral helpers. |
| **pandas** | Data loading and handling | Used in `data.py`, `dataset.py`, `util.py`. |
| **matplotlib** | Plotting | Data, predictions, losses, Gram plots. |
| **tqdm** | Progress bars | Training progress. |

Optional for notebook/display features:

- **IPython** — used in `gpr/model.py` for `display`, `HTML` (only needed in interactive/notebook contexts).

All other packages in the current `requirements.txt` (e.g. PyQt, playwright, pytest, Sphinx) are **not** required for running the core MO-LRN/mogptk code and likely come from the global environment.

### 3.3 Recommended Versions (for a minimal environment)

When using a **global or dedicated environment**, the following are sufficient to run the project:

```
numpy>=1.20,<3
scipy>=1.7
pandas>=1.0
matplotlib>=3.3
tqdm>=4.60
torch>=1.10
```

Exact versions can be pinned as needed (e.g. to match a specific PyTorch/CUDA stack).

### 3.4 Hardware

- **CPU:** Required.
- **GPU:** Optional. If CUDA is available, PyTorch will use it unless overridden via `mogptk.gpr.use_cpu()`.

---

## 4. Environment and How to Run

### 4.1 Using the Global Environment

You have been running the code in the **global** Python environment. To continue:

1. Ensure the global interpreter has the minimal dependencies above installed (e.g. `pip install torch numpy scipy pandas matplotlib tqdm`).
2. From the project root (e.g. `MO-LRN`), ensure `mogptk` is importable:
   - Either run from the project root so that `import mogptk` resolves to `./mogptk`, or
   - Install the package in development mode: `pip install -e .` (if a `setup.py` or `pyproject.toml` exists).
3. Run scripts or notebooks that use `mogptk` (e.g. `import mogptk` and instantiate `mogptk.models.molrn.MOLRN` or other models).

**Note:** The main package does not export `MOLRN` in `mogptk/__init__.py`. Use:

```python
from mogptk.models.molrn import MOLRN
# or
import mogptk
# then reference mogptk.models.molrn.MOLRN
```

### 4.2 Using the Existing Virtual Environment

A virtual environment is present at `venv_MOLRN/`. To use it:

```bash
source venv_MOLRN/bin/activate   # Linux/macOS
pip install -e .                 # if the project is set up as a package
python your_script.py
```

### 4.3 Running a Minimal Example (MOLRN)

```python
import numpy as np
from mogptk import DataSet
from mogptk.models.molrn import MOLRN

t = np.linspace(0, 10, 100)
y1 = np.sin(0.5 * t)
y2 = 2.0 * np.sin(0.2 * t)

dataset = DataSet(t, [y1, y2])
model = MOLRN(dataset, Q=2)
model.train()
model.predict()
dataset.plot()
```

---

## 5. Out of Scope (Current Document)

- Packaging and publishing to PyPI.
- CI/CD, automated tests, or code coverage.
- C or CUDA kernel implementations.
- Web or REST API.

---

## 6. References

- Documentation: `mogptk/documentation.md`
- MOGPTK: multi-output GP toolkit (MOSM, CSM, CONV, SM-LMC, etc.).
- MOLRN: Multi-Output Low-Rank Nonstationary kernel (real-valued), implemented in `mogptk/models/molrn.py` and `mogptk/gpr/multioutput.py`.

---

## 7. Document Control

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 0.1 | 2025-02-10 | — | Initial requirements document; global environment and minimal dependencies documented. |
