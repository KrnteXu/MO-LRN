# MO-LRN: Multi-output Low-rank Nonstationary Kernels

Official implementation of the paper:  
**"Revisiting Nonstationary Kernel Design for Multioutput Gaussian Processes"** Accepted at **ICLR 2026**.

---

## 🧪 Abstract
This repository contains the code for MO-LRN, a framework designed to handle nonstationary dynamics in multi-output Gaussian Processes. By leveraging flexible kernel designs, our method captures complex correlations across multiple objectives, outperforming standard stationary baselines in both synthetic and real-world high-dimensional dynamical systems.

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/KrnteXu/MO-LRN.git
cd MO-LRN
```
---

### 2. Environment Setup
```
python -m venv venv_molrn
source venv_molrn/bin/activate  # Windows: venv_molrn\Scripts\activate
pip install -r requirements.txt
```
---

## 🧪 Running the Demo
* **Notebook:** `toyexample.ipynb`
* **What it does:** Generates non-stationary multi-output data, fits the MO-LRN model, and visualizes the uncertainty quantification.

## ✒️ Citation
If you find our work useful for your research, please cite our paper:

```
@inproceedings{xu2026molrn,
  title={Revisiting Nonstationary Kernel Design for Multioutput Gaussian Processes},
  author={Xu, Qiaochu and Yang, Zi and Li, Ying and Zhang, Michael Minyi and Olmos, Pablo M.},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

## 📝 Acknowledgments
Our implementation builds upon the core structure of the [MOGPTK](https://github.com/GAMES-UChile/mogptk) library. We have extended and modified the framework to support the MO-LRN kernel architectures proposed in our paper.