# CFD-2d-euler-flux-limiters
2D Euler Isentropic Vortex benchmark comparing Minmod, VanLeer, MC, and SuperBee flux limiters

# Flux Limiter Comparison in a 2D Compressible Euler Solver (Isentropic Vortex)

**Course:** Computational Fluid Dynamics (ME-5330), IIT Hyderabad  
**Authors:** A Sri Manjunath Reddy (ME26MTECH11013), Aravind (CE26RESCH11012)  
**Date:** November 2026

## Overview
A 2D finite-volume compressible Euler solver in MATLAB comparing four TVD flux limiters (**Minmod**, **Van Leer**, **Monotonized Central (MC)**, and **SuperBee**) on the smooth advecting **2D Isentropic Vortex** benchmark ($\beta = 5.0$, $\gamma = 1.4$, periodic domain $[0,10]^2$).

## Numerical Method
- **Spatial discretization:** Non-reconstructed symmetric flux-limited finite-volume scheme blending Rusanov and central fluxes with unit-capped $\phi_{\text{eff}} \le 1$
- **Time integration:** Explicit 2nd-order SSP-RK2 ($\text{CFL} = 0.40$)
- **Analysis:** Global $L_1, L_2, L_\infty$ errors, vortex-core preservation metrics, grid convergence ($N_x = N_y \in \{80, 160, 240, 360\}$), and orthogonal deviation/diffusion/dispersion error decomposition

## Key Findings
- **MC** achieves the lowest global errors ($L_1(\rho) = 1.418 \times 10^{-2}$ at $360 \times 360$) and best core preservation, closely followed by **Van Leer**.
- **Minmod** preserves symmetry but is overly dissipative at the vortex core.
- **SuperBee** distorts circular symmetry and fails asymptotic convergence ($p_{L_\infty}(\rho) = 0.47$, with negative pairwise order on finest refinement).
- **Dispersion** accounts for over 80% of total error energy across all grids (exceeding 97% at $360 \times 360$).

## Repository Structure
- `src/` — MATLAB solver and post-processing script
- `results/` — Raw numerical output and convergence tables
- `report/` — Full project report

## How to Run
Open `src/isentropic_vortex_limiters.m` in MATLAB and run the script. It executes the single-grid ($80 \times 80$) comparison, the 4-grid convergence study, and generates all contour, centreline, and convergence plots.
