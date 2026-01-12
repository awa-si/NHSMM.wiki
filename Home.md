# NHSMM

**Neural Non‑Homogeneous Semi‑Markov Models** built on PyTorch.

NHSMM is a modular framework for sequence modeling where **state transitions, durations, and emissions can be parameterized by neural networks and conditioned on context**. It operates fully in log‑space, supports batching and GPU acceleration, and is designed for research‑grade experimentation with explicit duration modeling.

---

## Motivation

Classical HMMs assume memoryless (geometric) state durations and stationary dynamics. HSMMs relax the duration assumption but remain parametric and homogeneous. NHSMM generalizes both by:

* Allowing **explicit duration distributions** per state
* Supporting **non‑homogeneous dynamics** (time/context dependent)
* Using **neural parameterizations** for flexibility and scalability

This makes NHSMM suitable for speech, biological sequences, time‑series segmentation, and other structured sequential domains.

---

## Key Features

* Neural initial, transition, and duration models
* Context‑conditioned distributions
* Explicit duration modeling (Semi‑Markov)
* Non‑homogeneous dynamics
* Log‑space, numerically stable APIs
* Fully batched tensor operations
* GPU‑ready (PyTorch)

---

## Architecture Overview

NHSMM decomposes a model into independent, composable components:

* **Initial**: initial state distribution
* **Transition**: state‑to‑state dynamics (optionally context‑dependent)
* **Duration**: explicit state duration distributions

Each component derives from a shared **Neural** base class that handles:

* Parameter storage (`logits`)
* Context modulation
* Temperature scaling
* Optional projection layers

---

## Core Concepts

### Neural Base Class

All probabilistic components inherit from `Neural`, which provides:

* A fixed tensor `_shape`
* Learnable `logits`
* Optional context networks
* A unified `log_matrix()` interface

See: **Neural Base Class**

### Duration Modeling

Durations are modeled explicitly via categorical distributions over `[1..D]`, with optional decay biasing, masking, and soft gating.

See: **Duration Model**

### Non‑Homogeneity

Distributions may depend on:

* Time index
* External context tensors
* Global or state‑dependent modulation

This enables non‑stationary behavior without duplicating parameters.

---

## Tensor Shape Conventions

NHSMM follows strict shape conventions to ensure safe broadcasting:

* `B` — batch size
* `T` — time steps
* `K` — number of states
* `D` — max duration

Common tensors:

* Initial: `[B, K]`
* Transition: `[B, T, K, K]`
* Duration: `[B, T, K, D]`

See: **Tensor Shapes & Broadcasting**

---

## Initialization & Constraints

Parameters can be initialized using multiple strategies:

* Uniform
* Biased (duration decay)
* Normal (with temporal bias)

Stability mechanisms include:

* Logit clamping
* Masked invalid durations
* Jitter injection

See: **Initialization & Constraints**

---

## Training & Optimization

NHSMM is designed to integrate with standard PyTorch training loops.

Supported practices:

* Log‑likelihood maximization
* Duration regularization
* Temperature annealing
* Gradient‑based optimization

See: **Training & Optimization**

---

## Examples

* Minimal synthetic example
* Context‑conditioned duration modeling
* Duration bias regularization

See: **Examples**

---

## Roadmap

Planned and ongoing work:

* Neural transition modules
* Continuous duration distributions
* Variational inference utilities
* Benchmark datasets

---

## Citation

If you use NHSMM in academic work, please cite the repository (CITATION.cff).

---

## Getting Started

Start with:

1. **Overview**
2. **Neural Base Class**
3. **Duration Model**
4. **Examples**

---

## FAQ

Common questions, design choices, and implementation details.
