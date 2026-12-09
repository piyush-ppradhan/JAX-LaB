<h1 align="center">JAX-LaB</h1>

<div align="center">
<h4>

[Documentation](https://piyush-ppradhan.github.io/JAX-LaB/)  |  [Paper](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025MS005313?af=R)
</h4>
</div>

A Python-based, differentiable, massively parallel lattice Boltzmann library for modeling multiphase and multiphysics flows & physics-based machine learning.

## Key Features
- **JAX Ecosystem Integration:** Works with machine learning libraries such as [Equinox](https://github.com/patrick-kidger/equinox), [Flax](https://github.com/google/flax), [Haiku](https://github.com/deepmind/dm-haiku), and [Optax](https://github.com/google-deepmind/optax).
- **Differentiable LBM:** Provides differentiable kernels for physics and deep learning applications.
- **Scalable and Portable:** Runs on multi-core CPUs, GPUs, and TPUs, with distributed support for simulations spanning hundreds of GPUs and billions of cells.
- **Broad LBM Support:** Includes several boundary conditions and collision kernels, along with Shan-Chen and volume-of-fluid (VoF) multiphase, multiphysics, and multicomponent flow modeling.
- **User-Friendly Python Interface:** Written entirely in Python, simplifying simulation setup and making library easy to extend.
- **JAX Array and Shardmap:** Offers a NumPy-like interface while leaving performance optimization to the compiler.
- **GPU-Optimized:** Per-shard boundary indices, scalar wetting/force stencils, and a fused symbolic MRT collision path reduce memory traffic and compiled kernel size.
- **Visualization:** Supports multiple output options, including JAX-native ray tracer for in situ surface, volume, and vector-field rendering of GPU/TPU arrays.

## Capabilities
### Multiphase Flow Modeling
### 1. Shan-Chen
- Support for **high density ratio flows** (tested for density ratios > 10<sup>10</sup>) using 4th-order isotropic explicit finite difference (EFM) method for gradient computation.
- Incorporates **Equation of State (EOS)** to model multiphase flows. Currently implemented EOS include **Carnahan-Starling**, **Peng-Robinson**, **Redlich-Kwong**, **Redlich-Kwong-Soave**
and **VanderWaals**.
- **Density ratio independent surface tension** control by directly modifying pressure tensor (MRT model).

### Multicomponent Flow Support
Computations use *pytrees* to **model any number of components**, each with its own equation of state, initial condition, and boundary conditions, without requiring library modifications.

### Wetting model
- [Geometric wetting scheme](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.87.013301)
- [Improved virtual density scheme](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.100.053313)

### 2. Thermal Flow
- **Hybrid thermal LBM solver** for two- and three-dimensional **single-phase, multiphase, and multicomponent** flows.
- Thermal equation is solved using lattice-based finite-difference stencils and **fourth-order Runge-Kutta** time integration.

### 3. Volume of Fluid (VoF)
- **Two-lattice free-surface LBM** (Mohammadrezaei et al., 2026): liquid and gas each evolve on their own lattice and are coupled only at interface cells, enabling **physical density ratios** (e.g., air-water 1:1000) with a sharp interface.
- **Surface tension** from the interface curvature, **contact angles** at walls, and an optional **viscous normal-stress jump**.
- **BGK** and **MRT** collision on **D2Q9** and **D3Q19**; interface work runs only on a compacted band of interface cells, so its cost scales with interface size.

### Collision Models
- **BGK**
- **Multi-Relaxation Time (MRT)**
- **Cascaded (Central Moment)**
- **KBC**

### Lattice
- D2Q9
- D3Q19
- D3Q27

### Machine Learning
- Easy integration with JAX's ecosystem of machine learning libraries
- Differentiable LBM kernels both for single and multiphase flows
- Differentiable boundary conditions

### Compute Capabilities
- Distributed Multi-GPU support
- Mixed-Precision support (store vs compute)
- Local, per-shard boundary condition indices instead of global lists replicated on every device
- Scalar neighbor stencils for wetting and Shan-Chen force, avoiding per-direction streamed arrays
- Fused, symbolic MRT collision matrix

### Output
- Binary and ASCII VTK output using [PyVista](https://docs.pyvista.org/)
- HDF5/XDMF output using [h5py](https://docs.h5py.org/)
- JAX-native in-situ surface, refractive volume, and vector-field rendering and image output
- Distributed asynchronous checkpointing using [orbax](https://github.com/google/orbax) 
- 3D mesh voxelizer using [trimesh](https://trimesh.org/)

### Boundary Conditions
- **Equilibrium:** Sets prescribed velocity or pressure using equilibrium populations.
- **Full-Way Bounceback:** Reflects populations to impose a stationary, no-slip wall.
- **Half-Way Bounceback:** Imposes a no-slip wall halfway between fluid and solid nodes.
- **Do Nothing:** Allows populations to pass through unmodified.
- **Zou-He:** Imposes a prescribed velocity or pressure profile.
- **Regularized:** Provides a more stable, but more expensive, alternative to Zou-He.
- **Extrapolation Outflow:** Reduces wave reflections using extrapolation.
- **Non-Equilibrium Extrapolation:** Open boundary condition with prescribed density.
- **Exact Non-Equilibrium Extrapolation:** Mass-corrected open boundary condition with prescribed density.
- **Interpolated Bounceback:** Applies the Bouzidi scheme to curved or off-lattice walls.
- **Convective Outflow:** Supports outflow in applications such as porous media flow.
- **Dirichlet:** Prescribes temperature at the boundary.
- **Neumann:** Prescribes the normal temperature gradient.

## Performance
JAX-LaB delivers on the order of a **billion lattice updates per second** on a **single workstation-grade GPU** and exhibits good scaling when distributed across **multiple GPUs**. 

The following performance results where obtained on Columbia University's Ginsburg cluster (2 GPUs per node, so 4, 6 and 8 GPUs span 2, 3 and 4 nodes) for 500 time steps with `compute_MLUPS=True` (no I/O), D3Q19, FP32 arithmetic and FP32 storage.

> [!NOTE]
> If you are using JAX-LaB and have performance results for other hardware, please consider submitting them as a pull request.

### Single-Phase (BGK, lid-driven cavity): single GPU
```mermaid
---
config:
    themeVariables: {
        sectionBkgColor: "#99999999",
        altSectionBkgColor: "#00000000",
        titleColor: "#AFAFAF",
        textColor: "#AFAFAF",
        taskTextColor: "black",
        taskBorderColor: "#487E3A"
    }
    themeCSS: >
        [id$="Nvidia"] { fill: #76B900; stroke: #76B900 }
    gantt:
        titleTopMargin: 42
        topPadding: 70
        leftPadding: 260
        rightPadding: 5
        sectionFontSize: 20
        fontSize: 20
        barHeight: 20
        barGap: 3
        numberSectionStyles: 2
---
gantt

title [MLUPs/s] - D3Q19, FP32/FP32
dateFormat X
axisFormat %s

section A100 PCIe 40GB
	8351 :Nvidia, 0, 8351
section V100S PCIe 32GB
	5366 :Nvidia, 0, 5366
section A40 48GB
	2807 :Nvidia, 0, 2807
section Quadro RTX 8000 48GB
	1853 :Nvidia, 0, 1853
```
### Multiphase (MRT, Peng-Robinson droplet with wetting): single GPU
```mermaid
---
config:
    themeVariables: {
        sectionBkgColor: "#99999999",
        altSectionBkgColor: "#00000000",
        titleColor: "#AFAFAF",
        textColor: "#AFAFAF",
        taskTextColor: "black",
        taskBorderColor: "#487E3A"
    }
    themeCSS: >
        [id$="Nvidia"] { fill: #76B900; stroke: #76B900 }
    gantt:
        titleTopMargin: 42
        topPadding: 70
        leftPadding: 260
        rightPadding: 5
        sectionFontSize: 20
        fontSize: 20
        barHeight: 20
        barGap: 3
        numberSectionStyles: 2
---
gantt

title [MLUPs/s] - D3Q19, FP32/FP32
dateFormat X
axisFormat %s

section A100 PCIe 40GB
	4066 :Nvidia, 0, 4066
section V100S PCIe 32GB
	2313 :Nvidia, 0, 2313
section A40 48GB
	1501 :Nvidia, 0, 1501
section Quadro RTX 8000 48GB
	852 :Nvidia, 0, 852
```
### Single-Phase (BGK, lid-driven cavity): multi-GPU (weak scaling)
```mermaid
---
config:
    themeVariables: {
        sectionBkgColor: "#99999999",
        altSectionBkgColor: "#00000000",
        titleColor: "#AFAFAF",
        textColor: "#AFAFAF",
        taskTextColor: "black",
        taskBorderColor: "#487E3A"
    }
    themeCSS: >
        [id$="Nvidia"] { fill: #76B900; stroke: #76B900 }
    gantt:
        titleTopMargin: 42
        topPadding: 70
        leftPadding: 260
        rightPadding: 5
        sectionFontSize: 20
        fontSize: 20
        barHeight: 20
        barGap: 3
        numberSectionStyles: 2
---
gantt

title [MLUPs/s] - D3Q19, FP32/FP32
dateFormat X
axisFormat %s

section 8x A100 PCIe 40GB
	59360 :Nvidia, 0, 59360
section 6x A100 PCIe 40GB
	44600 :Nvidia, 0, 44600
section 4x A100 PCIe 40GB
	29750 :Nvidia, 0, 29750
section 2x A100 PCIe 40GB
	15116 :Nvidia, 0, 15116
section 1x A100 PCIe 40GB
	8351 :Nvidia, 0, 8351

section 8x V100S PCIe 32GB
	39260 :Nvidia, 0, 39260
section 6x V100S PCIe 32GB
	29500 :Nvidia, 0, 29500
section 4x V100S PCIe 32GB
	19700 :Nvidia, 0, 19700
section 2x V100S PCIe 32GB
	9999 :Nvidia, 0, 9999
section 1x V100S PCIe 32GB
	5366 :Nvidia, 0, 5366

section 8x A40 48GB
	21568 :Nvidia, 0, 21568
section 6x A40 48GB
	16180 :Nvidia, 0, 16180
section 4x A40 48GB
	10790 :Nvidia, 0, 10790
section 2x A40 48GB
	5440 :Nvidia, 0, 5440
section 1x A40 48GB
	2807 :Nvidia, 0, 2807

section 8x Quadro RTX 8000 48GB
	14205 :Nvidia, 0, 14205
section 6x Quadro RTX 8000 48GB
	10690 :Nvidia, 0, 10690
section 4x Quadro RTX 8000 48GB
	7168 :Nvidia, 0, 7168
section 2x Quadro RTX 8000 48GB
	3623 :Nvidia, 0, 3623
section 1x Quadro RTX 8000 48GB
	1853 :Nvidia, 0, 1853

```
### Multiphase (MRT, Peng-Robinson droplet with wetting): multi-GPU (weak scaling)
```mermaid
---
config:
    themeVariables: {
        sectionBkgColor: "#99999999",
        altSectionBkgColor: "#00000000",
        titleColor: "#AFAFAF",
        textColor: "#AFAFAF",
        taskTextColor: "black",
        taskBorderColor: "#487E3A"
    }
    themeCSS: >
        [id$="Nvidia"] { fill: #76B900; stroke: #76B900 }
    gantt:
        titleTopMargin: 42
        topPadding: 70
        leftPadding: 260
        rightPadding: 5
        sectionFontSize: 20
        fontSize: 20
        barHeight: 20
        barGap: 3
        numberSectionStyles: 2
---
gantt

title [MLUPs/s] - D3Q19, FP32/FP32
dateFormat X
axisFormat %s

section 8x A100 PCIe 40GB
	26970 :Nvidia, 0, 26970
section 6x A100 PCIe 40GB
	20250 :Nvidia, 0, 20250
section 4x A100 PCIe 40GB
	13500 :Nvidia, 0, 13500
section 2x A100 PCIe 40GB
	6853 :Nvidia, 0, 6853
section 1x A100 PCIe 40GB
	4066 :Nvidia, 0, 4066

section 8x V100S PCIe 32GB
	15720 :Nvidia, 0, 15720
section 6x V100S PCIe 32GB
	11800 :Nvidia, 0, 11800
section 4x V100S PCIe 32GB
	7850 :Nvidia, 0, 7850
section 2x V100S PCIe 32GB
	4003 :Nvidia, 0, 4003
section 1x V100S PCIe 32GB
	2313 :Nvidia, 0, 2313

section 8x A40 48GB
	10619 :Nvidia, 0, 10619
section 6x A40 48GB
	7970 :Nvidia, 0, 7970
section 4x A40 48GB
	5318 :Nvidia, 0, 5318
section 2x A40 48GB
	2672 :Nvidia, 0, 2672
section 1x A40 48GB
	1501 :Nvidia, 0, 1501

section 8x Quadro RTX 8000 48GB
	6033 :Nvidia, 0, 6033
section 6x Quadro RTX 8000 48GB
	4530 :Nvidia, 0, 4530
section 4x Quadro RTX 8000 48GB
	3028 :Nvidia, 0, 3028
section 2x Quadro RTX 8000 48GB
	1565 :Nvidia, 0, 1565
section 1x Quadro RTX 8000 48GB
	852 :Nvidia, 0, 852

```
### Single-Phase (BGK, lid-driven cavity): multi-GPU (strong scaling)
```mermaid
---
config:
    themeVariables: {
        sectionBkgColor: "#99999999",
        altSectionBkgColor: "#00000000",
        titleColor: "#AFAFAF",
        textColor: "#AFAFAF",
        taskTextColor: "black",
        taskBorderColor: "#487E3A"
    }
    themeCSS: >
        [id$="Nvidia"] { fill: #76B900; stroke: #76B900 }
    gantt:
        titleTopMargin: 42
        topPadding: 70
        leftPadding: 260
        rightPadding: 5
        sectionFontSize: 20
        fontSize: 20
        barHeight: 20
        barGap: 3
        numberSectionStyles: 2
---
gantt

title [MLUPs/s] - D3Q19, FP32/FP32
dateFormat X
axisFormat %s

section 8x A100 PCIe 40GB
	43710 :Nvidia, 0, 43710
section 6x A100 PCIe 40GB
	34440 :Nvidia, 0, 34440
section 4x A100 PCIe 40GB
	25170 :Nvidia, 0, 25170
section 2x A100 PCIe 40GB
	13681 :Nvidia, 0, 13681
section 1x A100 PCIe 40GB
	8351 :Nvidia, 0, 8351

section 8x V100S PCIe 32GB
	29030 :Nvidia, 0, 29030
section 6x V100S PCIe 32GB
	22870 :Nvidia, 0, 22870
section 4x V100S PCIe 32GB
	16710 :Nvidia, 0, 16710
section 2x V100S PCIe 32GB
	9086 :Nvidia, 0, 9086
section 1x V100S PCIe 32GB
	5366 :Nvidia, 0, 5366

section 8x A40 48GB
	16730 :Nvidia, 0, 16730
section 6x A40 48GB
	13130 :Nvidia, 0, 13130
section 4x A40 48GB
	9523 :Nvidia, 0, 9523
section 2x A40 48GB
	5191 :Nvidia, 0, 5191
section 1x A40 48GB
	2807 :Nvidia, 0, 2807

section 8x Quadro RTX 8000 48GB
	11175 :Nvidia, 0, 11175
section 6x Quadro RTX 8000 48GB
	8840 :Nvidia, 0, 8840
section 4x Quadro RTX 8000 48GB
	6510 :Nvidia, 0, 6510
section 2x Quadro RTX 8000 48GB
	3529 :Nvidia, 0, 3529
section 1x Quadro RTX 8000 48GB
	1853 :Nvidia, 0, 1853

```
### Multiphase (MRT, Peng-Robinson droplet with wetting): multi-GPU (strong scaling)
```mermaid
---
config:
    themeVariables: {
        sectionBkgColor: "#99999999",
        altSectionBkgColor: "#00000000",
        titleColor: "#AFAFAF",
        textColor: "#AFAFAF",
        taskTextColor: "black",
        taskBorderColor: "#487E3A"
    }
    themeCSS: >
        [id$="Nvidia"] { fill: #76B900; stroke: #76B900 }
    gantt:
        titleTopMargin: 42
        topPadding: 70
        leftPadding: 260
        rightPadding: 5
        sectionFontSize: 20
        fontSize: 20
        barHeight: 20
        barGap: 3
        numberSectionStyles: 2
---
gantt

title [MLUPs/s] - D3Q19, FP32/FP32
dateFormat X
axisFormat %s

section 8x A100 PCIe 40GB
	20530 :Nvidia, 0, 20530
section 6x A100 PCIe 40GB
	16100 :Nvidia, 0, 16100
section 4x A100 PCIe 40GB
	11670 :Nvidia, 0, 11670
section 2x A100 PCIe 40GB
	6278 :Nvidia, 0, 6278
section 1x A100 PCIe 40GB
	4066 :Nvidia, 0, 4066

section 8x V100S PCIe 32GB
	13020 :Nvidia, 0, 13020
section 6x V100S PCIe 32GB
	10220 :Nvidia, 0, 10220
section 4x V100S PCIe 32GB
	7410 :Nvidia, 0, 7410
section 2x V100S PCIe 32GB
	3983 :Nvidia, 0, 3983
section 1x V100S PCIe 32GB
	2313 :Nvidia, 0, 2313

section 8x A40 48GB
	7844 :Nvidia, 0, 7844
section 6x A40 48GB
	6140 :Nvidia, 0, 6140
section 4x A40 48GB
	4426 :Nvidia, 0, 4426
section 2x A40 48GB
	2388 :Nvidia, 0, 2388
section 1x A40 48GB
	1501 :Nvidia, 0, 1501

section 8x Quadro RTX 8000 48GB
	4899 :Nvidia, 0, 4899
section 6x Quadro RTX 8000 48GB
	3850 :Nvidia, 0, 3850
section 4x Quadro RTX 8000 48GB
	2808 :Nvidia, 0, 2808
section 2x Quadro RTX 8000 48GB
	1505 :Nvidia, 0, 1505
section 1x Quadro RTX 8000 48GB
	852 :Nvidia, 0, 852

```

## Documentation
Complete API documentation is available [here](https://piyush-ppradhan.github.io/JAX-LaB/), or you can build and preview it locally:
```bash
pip install -e ".[docs]"
zensical serve
```

## Installation Guide
JAX-LaB is distributed as the `jax-lab` package (import name `jax_lab`). The default install targets CPU:
```bash
pip install jax-lab
```

### Accelerator support
Hardware acceleration is selected through dependency extras, which delegate the compiled backend packages to [JAX's own extras](https://docs.jax.dev/en/latest/installation.html):
```bash
pip install "jax-lab[cuda13]"   # NVIDIA GPU (CUDA 13, bundled)
pip install "jax-lab[cuda12]"   # NVIDIA GPU (CUDA 12, bundled)
pip install "jax-lab[tpu]"      # Google TPU
pip install "jax-lab[rocm]"     # AMD GPU (ROCm, local toolkit)
```
Use `cuda13-local`/`cuda12-local` instead if you manage the CUDA toolkit yourself.

### Optional I/O and visualization dependencies
The I/O and visualization utilities load their dependencies lazily (at call time, not at import time), so the core solver runs without them. The following packages are only needed if you call the corresponding functions:

| Package | Required by |
|---|---|
| [PyVista](https://docs.pyvista.org/) | `save_fields_vtk`, `save_BCs_vtk`, `live_volume_rendering` |
| [h5py](https://docs.h5py.org/) | `save_fields_hdf5_xdmf` |
| [matplotlib](https://matplotlib.org/) | `save_image`, `live_volume_rendering` |
| [trimesh](https://trimesh.org/) + [Rtree](https://rtree.readthedocs.io/en/stable/) | `voxelize_stl` |

Calling one of these functions without its dependency installed raises an `ImportError` naming the missing package. The `io` extra installs all of them at once (recommended for running the examples, most of which write VTK or image output):
```bash
pip install "jax-lab[io]"
```
Extras can be combined, e.g. `pip install "jax-lab[cuda13,io]"`.

### Development install
To work on JAX-LaB itself or run the bundled examples, install from source in editable mode:
```bash
git clone https://github.com/piyush-ppradhan/JAX-LaB
cd JAX-LaB
pip install -e ".[dev,io]"
```

> [!NOTE]
> On macOS, please use the standard CPU installation, as JAX does not support GPU acceleration on this platform.

Run an example:
```bash
python3 examples/isothermal/singlephase/cavity2d.py
```
## Citation
```bibtex
@article{pradhan_jax-lab_2026,
    title = {{JAX}-{LaB}: {A} {High}-{Performance}, {Differentiable} {Lattice} {Boltzmann} {Library} for {Modeling} {Multiphase} {Fluid} {Dynamics} in {Geosciences} and {Engineering}},
    volume = {18},
    copyright = {© 2026 The Author(s). Journal of Advances in Modeling Earth Systems published by Wiley Periodicals LLC on behalf of American Geophysical Union.},
    issn = {1942-2466},
    shorttitle = {{JAX}-{LaB}},
    url = {https://onlinelibrary.wiley.com/doi/abs/10.1029/2025MS005313},
    doi = {10.1029/2025MS005313},
    language = {en},
    number = {2},
    urldate = {2026-02-20},
    journal = {Journal of Advances in Modeling Earth Systems},
    author = {Pradhan, Piyush and Gentine, Pierre and Kelly, Shaina},
    year = {2026},
    keywords = {GPU, JAX, Lattice Boltzmann method, Python, Shan-Chen method, multiphase flow},
    pages = {e2025MS005313},
}
```
