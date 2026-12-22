# FEniCSx-Transient-Heat-Equation
Finite element implementation of the 2D transient heat equation using FEniCSx and backward Euler time integration, including analytical-solution comparison, numerical error evaluation, PyVista visualization, and XDMF output.
# Transient Heat Equation Using FEniCSx

## Overview

This repository presents a finite element implementation of
the two-dimensional transient heat equation using FEniCSx.

The numerical solution is compared against a manufactured
analytical solution based on the FEniCSx tutorial by
Jørgen S. Dokken.

## Problem Configuration

- Domain: Two-dimensional unit square
- Mesh resolution: 8 x 8
- Finite elements: First-order Lagrange (P1)
- Time integration: Backward Euler
- Final time: 2.0
- Number of time steps: 10
- Time step size: 0.2
- Alpha: 3.0
- Beta: 1.2
- Time-dependent Dirichlet boundary conditions

## Numerical Features

- Finite element variational formulation using UFL
- Backward Euler time discretization
- PETSc matrix and vector assembly
- LU factorization using MUMPS
- Time-dependent boundary conditions
- L2 difference and maximum nodal error evaluation
- Numerical and analytical solution comparison
- PyVista split-view visualization
- Numerical and analytical solution overlay
- XDMF output for ParaView

## Requirements

- Python
- FEniCSx (DOLFINx)
- UFL
- NumPy
- MPI4Py
- PETSc4Py with MUMPS
- Matplotlib
- PyVista

## How to Run

Execute the script in a compatible FEniCSx environment:

```bash
python fenicsx_transient_heat_equation.py
```

## Output Files

- Compression_SplitView.png
- Compression_transparency.png
- heat_solution.xdmf
- heat_solution.h5

## Error Evaluation

The L2 difference is evaluated against the interpolated
analytical solution in the P1 finite element space.
The maximum error is evaluated at the degrees of freedom.

## Reference and Attribution

Dokken, J. S. (2023). The FEniCSx Tutorial.
The Heat Equation: A Known Analytical Solution.

https://jsdokken.com/dolfinx-tutorial/stable/chapter2/heat_code.html

The original tutorial is licensed under CC BY 4.0:

https://creativecommons.org/licenses/by/4.0/

Adaptations include adjusted mesh and time parameters,
additional error evaluation, and PyVista visualization.

## Adapted Implementation By

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
Email: mxr861@case.edu
