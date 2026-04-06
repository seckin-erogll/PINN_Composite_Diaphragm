"""
loss_functions.py
=================
Loss terms for the FvK PINN.

  L_total = w_pde · L_pde
          + w_bc  · L_bc
          + w_con · L_contact
          + w_dat · L_data

L_pde      — FvK bending + compatibility residuals at interior collocation pts
L_bc       — soft enforcement of immovable-edge condition on F at r=a
L_contact  — touch-mode penalty: w(r) ≤ g for all r (inequality)
L_data     — mean-squared error against COMSOL capacitance data

Normalisation
-------------
Each residual is normalised by its characteristic scale before squaring
so that all loss terms are dimensionless O(1) at the start of training.
"""

from __future__ import annotations
import torch
import numpy as np
from fvk_residuals import fvk_residuals, _safe_grad


# ---------------------------------------------------------------------------
# Characteristic scales for residual normalisation
# ---------------------------------------------------------------------------
P_SCALE   = 1000.0     # Pa   — typical pressure
F_SCALE   = 1e-6       # N    — typical Airy function magnitude
W_SCALE   = 5e-6       # m    — typical deflection at moderate pressure
C_SCALE   = 1e-12      # F    — 1 pF  — typical capacitance


# ---------------------------------------------------------------------------
# PDE loss
# ---------------------------------------------------------------------------
def loss_pde(
    w:     torch.Tensor,    # [N,1]  deflection
    F:     torch.Tensor,    # [N,1]  Airy stress function
    r:     torch.Tensor,    # [N,1]  collocation points  (requires_grad=True)
    P:     torch.Tensor,    # [N,1]  pressure
    D_eff: float,
    C_mem: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (loss_bending, loss_compat), both normalised scalars.
    """
    res_bend, res_comp = fvk_residuals(w, F, r, P, D_eff, C_mem)

    # Normalise: divide by characteristic forcing scale before squaring
    loss_b = torch.mean((res_bend / P_SCALE) ** 2)
    loss_c = torch.mean((res_comp / (C_mem * (W_SCALE / (400e-6))**2 / (400e-6))) ** 2)
    return loss_b, loss_c


# ---------------------------------------------------------------------------
# Boundary condition loss  (immovable edge: εθ(a)=0)
# ---------------------------------------------------------------------------
def loss_bc_immovable(
    F:     torch.Tensor,    # evaluated at r=a
    r_bc:  torch.Tensor,    # [M,1]  = a  (edge points, requires_grad=True)
    A_eff: float,           # extensional stiffness
    B_nu:  float,           # ν-weighted extensional stiffness
) -> torch.Tensor:
    """
    Immovable clamped edge:  εθ(a) = 0
        εθ = (A_eff · Nt − B_nu · Nr) / (A_eff² − B_nu²)  = 0
        → A_eff · F''(a) − B_nu · F'(a)/a = 0

    Returns normalised scalar loss.
    """
    F1 = _safe_grad(F,  r_bc)
    F2 = _safe_grad(F1, r_bc)

    Nr_bc  = F1 / r_bc           # radial membrane force at edge
    Nt_bc  = F2                  # hoop membrane force at edge
    eps_t  = (A_eff * Nt_bc - B_nu * Nr_bc) / (A_eff**2 - B_nu**2)

    # Normalise by A_eff scale
    scale = 1.0 / A_eff
    return torch.mean((eps_t / scale) ** 2)


# ---------------------------------------------------------------------------
# Contact (touch-mode) penalty
# ---------------------------------------------------------------------------
def loss_contact(
    w:   torch.Tensor,    # [N,1]  deflection
    g:   float,           # initial air gap [m]
) -> torch.Tensor:
    """
    Inequality constraint: w(r) ≤ g (diaphragm cannot go past electrode).
    Implemented as a one-sided quadratic penalty:
        L_contact = mean( max(0, w − g)² ) / g²
    """
    violation = torch.clamp(w - g, min=0.0)
    return torch.mean(violation**2) / g**2


# ---------------------------------------------------------------------------
# Data loss  (against capacitance C or deflection profile)
# ---------------------------------------------------------------------------
def loss_data_capacitance(
    C_pred: torch.Tensor,   # [M]  predicted capacitance [F]
    C_meas: torch.Tensor,   # [M]  measured/COMSOL capacitance [F]
) -> torch.Tensor:
    """MSE on capacitance, normalised by C_SCALE²."""
    return torch.mean(((C_pred - C_meas) / C_SCALE) ** 2)


def loss_data_deflection(
    w_pred: torch.Tensor,   # [M,1] predicted deflection [m]
    w_meas: torch.Tensor,   # [M,1] measured deflection [m]
) -> torch.Tensor:
    """MSE on deflection profile, normalised by W_SCALE²."""
    return torch.mean(((w_pred - w_meas) / W_SCALE) ** 2)


# ---------------------------------------------------------------------------
# Total weighted loss
# ---------------------------------------------------------------------------
def total_loss(
    w:         torch.Tensor,
    F:         torch.Tensor,
    r:         torch.Tensor,
    r_bc:      torch.Tensor,
    F_bc:      torch.Tensor,
    P:         torch.Tensor,
    D_eff:     float,
    C_mem:     float,
    A_eff:     float,
    B_nu:      float,
    g:         float,
    C_pred:    torch.Tensor | None = None,
    C_meas:    torch.Tensor | None = None,
    weights:   dict | None = None,
) -> tuple[torch.Tensor, dict]:
    """
    Compute total weighted loss and return a dict of individual terms
    for logging.

    Default weights:
        pde_bend=1.0, pde_comp=1.0, bc=0.1, contact=1.0, data=10.0
    """
    if weights is None:
        weights = dict(pde_bend=1.0, pde_comp=1.0, bc=0.1,
                       contact=1.0, data=10.0)

    lb, lc = loss_pde(w, F, r, P, D_eff, C_mem)
    lbc    = loss_bc_immovable(F_bc, r_bc, A_eff, B_nu)
    lcon   = loss_contact(w, g)

    terms = {
        "pde_bend": lb,
        "pde_comp": lc,
        "bc":       lbc,
        "contact":  lcon,
    }

    L = (weights["pde_bend"] * lb
       + weights["pde_comp"] * lc
       + weights["bc"]       * lbc
       + weights["contact"]  * lcon)

    if C_pred is not None and C_meas is not None:
        ld = loss_data_capacitance(C_pred, C_meas)
        terms["data"] = ld
        L = L + weights["data"] * ld

    terms["total"] = L
    return L, terms


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from laminate_properties import diaphragm_properties
    from networks import DiaphragmPINN
    import torch

    print("\nLoss Functions — Test")
    print("=" * 60)

    torch.manual_seed(0)
    a_val = 400e-6
    t1, t2, t3 = 1e-6, 0.2e-6, 4e-6
    g_gap = 9e-6   # initial air gap [m]

    props  = diaphragm_properties(t1, t2, t3)
    D_eff  = props["D_eff"]
    C_mem  = props["C_mem"]
    A_eff  = props["A_eff"]
    B_nu   = props["B_nu"]

    model = DiaphragmPINN()

    # Interior collocation points
    N    = 40
    r_np = np.linspace(0.01*a_val, 0.99*a_val, N)
    r_col= torch.tensor(r_np, dtype=torch.float32).reshape(N,1).requires_grad_(True)
    ones = torch.ones(N, 1)
    P_col= ones * 5000.0
    t1_c = ones * t1
    t3_c = ones * t3
    a_c  = ones * a_val

    w_col, F_col = model(r_col, P_col, t1_c, t3_c, a_c)

    # Edge points for BC
    r_bc_np = np.full(5, a_val)
    r_bc    = torch.tensor(r_bc_np, dtype=torch.float32).reshape(5,1).requires_grad_(True)
    ones_bc = torch.ones(5,1)
    _, F_bc = model(r_bc, ones_bc*5000., ones_bc*t1, ones_bc*t3, ones_bc*a_val)

    # Individual losses
    lb, lc  = loss_pde(w_col, F_col, r_col, P_col, D_eff, C_mem)
    lbc     = loss_bc_immovable(F_bc, r_bc, A_eff, B_nu)
    lcon    = loss_contact(w_col, g_gap)

    print(f"\n  Individual loss terms (untrained network):")
    print(f"    L_pde_bend  = {lb.item():.4e}")
    print(f"    L_pde_comp  = {lc.item():.4e}")
    print(f"    L_bc        = {lbc.item():.4e}")
    print(f"    L_contact   = {lcon.item():.4e}")

    # Total loss
    L, terms = total_loss(
        w_col, F_col, r_col, r_bc, F_bc, P_col,
        D_eff, C_mem, A_eff, B_nu, g_gap
    )
    print(f"\n  Total loss = {L.item():.4e}")
    assert L.item() > 0, "Loss should be positive"

    # Backprop check
    L.backward()
    has_grads = all(
        p.grad is not None
        for p in model.parameters()
        if p.requires_grad
    )
    print(f"\n  Backprop through total loss: {'✓ all grads exist' if has_grads else '✗ missing grads'}")
    assert has_grads, "Gradient flow broken!"

    print("\nFile 4 completed successfully.")
