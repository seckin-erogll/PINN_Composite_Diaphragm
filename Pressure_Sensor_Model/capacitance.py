"""
capacitance.py
==============
Numerical capacitance C(P) integration from the PINN deflection profile.

Sensor geometry (from Atik 2020 / ICCHMT 2025 paper):
    - Circular diaphragm, radius a
    - Initial gap g between top electrode (on diaphragm) and bottom electrode
    - Dielectric layers: t3 (top parylene, on diaphragm) + t4 (bottom adhesion layer)
      For our sensor: effective insulator = t3/εp  (t4 assumed thin/negligible)
    - Capacitance:  C = ∫₀ᵃ  2πr ε₀ / [g - w(r) + (t3+t4)/εp]  dr

In touch mode (w(r) ≥ g at inner zone, contact radius b):
    - Inner zone r ∈ [0, b]:  diaphragm touches bottom electrode
        C_touch = ∫₀ᵇ 2πr ε₀ / [(t3+t4)/εp]  dr  = π b² ε₀ εp / (t3+t4)
    - Outer zone r ∈ [b, a]:  normal gap integral

Reference model (Atik assumed shape)
--------------------------------------
C_atik = ε₀πa²  arctanh(√(3 w_avg/h)) / √(3 w_avg/h)
where h = g + (t3+t4)/εp  (effective gap including dielectric)
"""

from __future__ import annotations
import numpy as np
import torch
from scipy.integrate import quad


# Default geometry constants (from Atik Table 1 and ICCHMT paper)
G_DEFAULT  = 9.0e-6    # m   initial air gap
T4_DEFAULT = 0.0e-6    # m   bottom adhesion parylene (neglected here)
EPS0       = 8.85e-12  # F/m
EPS_P      = 3.15      # parylene-C dielectric constant


# ---------------------------------------------------------------------------
# PINN-based capacitance (from numerical deflection profile)
# ---------------------------------------------------------------------------
def compute_capacitance_pinn(
    r_np:  np.ndarray,   # [N] radial coordinates [m]  (sorted 0 → a)
    w_np:  np.ndarray,   # [N] deflection [m]  (positive = toward electrode)
    g:     float,        # initial gap [m]
    t3:    float,        # top parylene thickness [m]
    t2:    float,        # gold thickness [m]  (not in gap, just for geometry)
    eps0:  float = EPS0,
    eps_p: float = EPS_P,
    t4:    float = T4_DEFAULT,
) -> float:
    """
    Numerically integrate capacitance from the PINN deflection profile w(r).

    Handles both non-touch mode and touch mode automatically.

    C = ∫₀ᵃ  2πr ε₀ / [g - w(r) + d_ins]  dr

    where d_ins = (t3 + t4) / εp  (effective dielectric thickness in gap units)

    In touch mode: clamp gap to d_ins for r where w(r) ≥ g.
    """
    d_ins = (t3 + t4) / eps_p    # [m]  effective insulator equivalent gap

    # Clamp: gap cannot go below d_ins (physical contact)
    gap = np.maximum(g - w_np + d_ins, d_ins)

    # Trapezoidal integration  ∫₀ᵃ 2πr / gap  dr
    integrand = 2.0 * np.pi * r_np / gap
    C = eps0 * np.trapz(integrand, r_np)
    return float(C)


def compute_capacitance_pinn_torch(
    r:    torch.Tensor,   # [N,1] radial coordinates [m]
    w:    torch.Tensor,   # [N,1] deflection [m]
    g:    float,
    t3:   float,
    t2:   float,
    eps0: float = EPS0,
    eps_p: float = EPS_P,
    t4:   float = T4_DEFAULT,
) -> torch.Tensor:
    """
    Differentiable (torch) version of capacitance integral.
    Used for data loss during training.
    """
    d_ins   = (t3 + t4) / eps_p
    gap     = torch.clamp(g - w + d_ins, min=d_ins)
    integrand = 2.0 * np.pi * r / gap

    # Trapezoidal rule in torch
    dr    = r[1:] - r[:-1]
    avg_f = (integrand[1:] + integrand[:-1]) / 2.0
    C     = eps0 * torch.sum(avg_f * dr)
    return C


# ---------------------------------------------------------------------------
# Contact radius b(P)
# ---------------------------------------------------------------------------
def contact_radius(
    r_np: np.ndarray,
    w_np: np.ndarray,
    g:    float,
) -> float:
    """
    Estimate the contact radius b from the deflection profile.
    b = largest r where w(r) >= g.
    Returns 0 if no contact.
    """
    in_contact = w_np >= g
    if not np.any(in_contact):
        return 0.0
    return float(np.max(r_np[in_contact]))


# ---------------------------------------------------------------------------
# Atik reference model C(P)
# ---------------------------------------------------------------------------
def capacitance_atik(
    P:    float | np.ndarray,  # pressure [Pa]
    a:    float,               # radius [m]
    D_eff: float,              # bending rigidity [N·m]
    A_eff: float,              # extensional stiffness [N/m]
    nu_eff: float,             # effective Poisson ratio
    g:    float = G_DEFAULT,
    t3:   float = 4e-6,
    t2:   float = 0.2e-6,
    t4:   float = T4_DEFAULT,
    eps0: float = EPS0,
    eps_p: float = EPS_P,
) -> np.ndarray:
    """
    Atik (2020) capacitance formula using the assumed shape w(r)=(1-r²/a²)².

    C = ε₀πa²  arctanh(√(3 w_avg/h)) / √(3 w_avg/h)
    where h = g + (t3+t4)/εp

    Uses Atik spring constants to solve for w_avg(P).
    """
    from laminate_properties import diaphragm_properties, spring_constants_atik

    props = diaphragm_properties(t1=1e-6, t2=t2, t3=t3)
    k1, k3 = spring_constants_atik(props, a)
    h = g + (t3 + t4) / eps_p

    P_arr = np.atleast_1d(P).astype(float)
    C_out = np.zeros_like(P_arr)

    for i, Pi in enumerate(P_arr):
        if Pi == 0.0:
            # Zero-pressure capacitance
            C_out[i] = eps0 * np.pi * a**2 / h
            continue
        # Solve  Pi π a² = k1 w_avg + k3 w_avg³
        coeffs = [k3, 0.0, k1, -Pi * np.pi * a**2]
        roots  = np.roots(coeffs)
        real_pos = [r.real for r in roots if abs(r.imag) < 1e-10 and r.real > 0]
        if not real_pos:
            C_out[i] = np.nan
            continue
        w_avg = min(real_pos)
        w0    = 3.0 * w_avg   # peak deflection

        d_ins = (t3 + t4) / eps_p

        if w0 >= g:
            # Touch mode — contact radius from assumed shape: b = a√(1-√(g/w0))
            b = a * np.sqrt(max(0.0, 1.0 - np.sqrt(g / w0)))
            # Touch region: diaphragm rests on insulator
            if t3 + t4 > 0:
                C_touch = eps0 * eps_p * np.pi * b**2 / (t3 + t4)
            else:
                C_touch = 0.0
            # Non-touch annular region: numerical integral with assumed shape
            if b < a:
                r_out     = np.linspace(b, a, 200)
                xi        = (r_out / a)**2
                w_out     = w0 * (1.0 - xi)**2
                gap_out   = np.maximum(g - w_out + d_ins, d_ins)
                integrand = 2.0 * np.pi * r_out / gap_out
                C_ann     = eps0 * np.trapz(integrand, r_out)
            else:
                C_ann = 0.0
            C_out[i] = C_touch + C_ann
        else:
            # Non-touch: analytic Atik formula
            # C = (ε₀πa²/h) · arctanh(√(3w_avg/h)) / √(3w_avg/h)
            x = np.sqrt(3.0 * w_avg / h)
            if x < 1e-6:
                C_out[i] = eps0 * np.pi * a**2 / h   # linear limit
            else:
                x_safe    = min(x, 0.9999)
                C_out[i]  = eps0 * np.pi * a**2 / h * np.arctanh(x_safe) / x_safe

    return C_out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from laminate_properties import diaphragm_properties
    from networks import DiaphragmPINN
    import torch

    print("\nCapacitance Module — Test")
    print("=" * 60)

    a_val = 400e-6
    t1, t2, t3 = 1e-6, 0.2e-6, 4e-6
    g = G_DEFAULT

    props  = diaphragm_properties(t1, t2, t3)
    D_eff  = props["D_eff"]

    # ---- Test 1: zero-pressure capacitance (parallel plate) ----------------
    r_np   = np.linspace(1e-9, a_val, 500)
    w_zero = np.zeros_like(r_np)
    C0     = compute_capacitance_pinn(r_np, w_zero, g, t3, t2)
    d_ins  = t3 / EPS_P
    C0_pp  = EPS0 * np.pi * a_val**2 / (g + d_ins)   # parallel plate
    print(f"\n  Test 1 — Zero-pressure capacitance:")
    print(f"    Numerical:      {C0*1e15:.4f} fF")
    print(f"    Parallel plate: {C0_pp*1e15:.4f} fF")
    print(f"    Relative error: {abs(C0-C0_pp)/C0_pp*100:.4f} %")
    assert abs(C0 - C0_pp) / C0_pp < 0.001, "Zero-P capacitance error > 0.1%"
    print(f"    ✓ Agreement < 0.1%")

    # ---- Test 2: Atik model vs data ----------------------------------------
    print(f"\n  Test 2 — Atik C(P) for t3=4µm, a=400µm:")
    P_test = np.array([0, 1000, 3000, 5000, 8000, 12000], dtype=float)
    C_atik = capacitance_atik(P_test, a_val, D_eff, props["A_eff"],
                               props["nu_eff"], g=g, t3=t3, t2=t2)
    print(f"  {'P (Pa)':>10} {'C_Atik (fF)':>14}")
    for Pi, Ci in zip(P_test, C_atik):
        print(f"  {int(Pi):>10d} {Ci*1e15:>14.2f}")

    # ---- Test 3: compare with COMSOL data at P=0 ---------------------------
    # From dataset: C(P=0, a=400µm, t3=4µm) = 384.09 fF
    C_data_0 = 384.09e-15   # fF → F
    print(f"\n  Test 3 — Zero-pressure vs dataset:")
    print(f"    C(P=0) from dataset = {C_data_0*1e15:.2f} fF")
    print(f"    C(P=0) from code    = {C0*1e15:.2f} fF")
    ratio = C0 / C_data_0
    print(f"    Ratio = {ratio:.4f}  (gap or geometry assumption may differ)")

    # ---- Test 4: PINN network prediction (untrained — just checks shape) ---
    print(f"\n  Test 4 — Capacitance from untrained PINN:")
    torch.manual_seed(0)
    model = DiaphragmPINN()
    r_np2 = np.linspace(0.001*a_val, 0.999*a_val, 100)
    r_t   = torch.tensor(r_np2, dtype=torch.float32).reshape(-1,1)
    P_t   = torch.full_like(r_t, 5000.0)
    t1_t  = torch.full_like(r_t, t1)
    t3_t  = torch.full_like(r_t, t3)
    a_t   = torch.full_like(r_t, a_val)
    with torch.no_grad():
        w_pred = model.net_w(r_t, P_t, t1_t, t3_t, a_t).numpy().ravel()
    C_pinn = compute_capacitance_pinn(r_np2, w_pred, g, t3, t2)
    print(f"    Predicted C(5000 Pa) = {C_pinn*1e15:.2f} fF  (untrained)")
    print(f"    Max deflection = {w_pred.max()*1e6:.4f} µm")
    print(f"    ✓ Capacitance computed from PINN profile")

    print("\nFile 6 completed successfully.")
