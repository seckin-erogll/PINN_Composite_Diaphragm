"""
fvk_residuals.py
================
Föppl-von Kármán (FvK) equation residuals for an axisymmetric clamped
circular laminate plate under uniform pressure P.

Two coupled 4th-order ODEs in r ∈ [0, a]:

  ODE 1 — Bending:
    D_eff · ΔΔw = P + (F'/r)·w'' + F''·(w'/r)

  ODE 2 — Compatibility (Airy stress function F):
    ΔΔF = -C_mem · w'' · w' / r

  where  ΔΔ(·) = (·)'''' + 2(·)'''/r − (·)''/r² + (·)'/r³

All derivatives computed by PyTorch autograd (no finite differences).

Sign convention
---------------
w  > 0   downward deflection (toward bottom electrode)
F        Airy stress function  [N]  ;  Nr = F'/r,  Nt = F''
"""

from __future__ import annotations
import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Biharmonic operator  ΔΔf  for a scalar field f(r)
# ---------------------------------------------------------------------------
def biharmonic(f: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """
    Compute ΔΔf = f'''' + 2f'''/r − f''/r² + f'/r³
    using four successive autograd differentiations.

    Parameters
    ----------
    f : Tensor [N, 1]   field values at collocation points
    r : Tensor [N, 1]   radial coordinates (requires_grad=True)

    Returns
    -------
    Tensor [N, 1]   biharmonic of f at each r
    """
    ones = torch.ones_like(f)
    f1 = torch.autograd.grad(f,  r, grad_outputs=ones, create_graph=True)[0]
    f2 = torch.autograd.grad(f1, r, grad_outputs=ones, create_graph=True)[0]
    f3 = torch.autograd.grad(f2, r, grad_outputs=ones, create_graph=True)[0]
    f4 = torch.autograd.grad(f3, r, grad_outputs=ones, create_graph=True)[0]
    return f4 + 2.0*f3/r - f2/r**2 + f1/r**3


def get_derivatives(f: torch.Tensor, r: torch.Tensor) -> tuple:
    """Return (f, f', f'', f''') via autograd."""
    ones = torch.ones_like(f)
    f1 = torch.autograd.grad(f,  r, grad_outputs=ones, create_graph=True)[0]
    f2 = torch.autograd.grad(f1, r, grad_outputs=ones, create_graph=True)[0]
    f3 = torch.autograd.grad(f2, r, grad_outputs=ones, create_graph=True)[0]
    return f, f1, f2, f3


# ---------------------------------------------------------------------------
# FvK residuals
# ---------------------------------------------------------------------------
def _safe_grad(f: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Autograd derivative; returns zeros if f has no grad path through r."""
    try:
        g = torch.autograd.grad(
            f, r, grad_outputs=torch.ones_like(f),
            create_graph=True, allow_unused=True
        )[0]
        return g if g is not None else torch.zeros_like(r)
    except RuntimeError:
        return torch.zeros_like(r)


def fvk_residuals(
    w:     torch.Tensor,   # [N,1] deflection
    F:     torch.Tensor,   # [N,1] Airy stress function
    r:     torch.Tensor,   # [N,1] radial coordinate (requires_grad=True)
    P:     float | torch.Tensor,  # uniform pressure [Pa]
    D_eff: float,          # bending rigidity [N·m]
    C_mem: float,          # membrane stiffness for compatibility [N/m]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Residuals of the two FvK ODEs.

    Returns
    -------
    res_bend : [N,1]  residual of bending equation     (should → 0)
    res_comp : [N,1]  residual of compatibility equation (should → 0)
    """
    # --- derivatives of w ---
    w1 = _safe_grad(w,  r)
    w2 = _safe_grad(w1, r)
    w3 = _safe_grad(w2, r)
    w4 = _safe_grad(w3, r)

    # --- derivatives of F ---
    F1 = _safe_grad(F,  r)
    F2 = _safe_grad(F1, r)
    F3 = _safe_grad(F2, r)
    F4 = _safe_grad(F3, r)

    # biharmonic
    delta2_w = w4 + 2.0*w3/r - w2/r**2 + w1/r**3
    delta2_F = F4 + 2.0*F3/r - F2/r**2 + F1/r**3

    # coupling terms (von Kármán bracket)
    # Nr = F'/r,  Nt = F''
    Nr = F1 / r
    Nt = F2
    vonK = Nr * w2 + Nt * w1 / r     # (F'/r)·w'' + F''·(w'/r)

    # bending residual
    res_bend = D_eff * delta2_w - P - vonK

    # compatibility residual
    res_comp = delta2_F + C_mem * w2 * w1 / r

    return res_bend, res_comp


# ---------------------------------------------------------------------------
# Timoshenko linear analytical solution  (for validation)
# ---------------------------------------------------------------------------
def timoshenko_linear(r_np: np.ndarray, P: float, D_eff: float, a: float) -> np.ndarray:
    """
    Small-deflection (linear) solution for clamped circular plate under
    uniform pressure P:

        w(r) = P·a⁴ / (64·D) · (1 − r²/a²)²

    This is the exact solution when stretching is negligible (linear regime).
    """
    xi = (r_np / a)**2
    return P * a**4 / (64.0 * D_eff) * (1.0 - xi)**2


# ---------------------------------------------------------------------------
# Validation: check residuals against Timoshenko analytical solution
# ---------------------------------------------------------------------------
def validate_linear_residual(
    D_eff: float,
    C_mem: float,
    a: float,
    P: float = 100.0,       # small pressure → linear regime
    N: int = 100,
) -> dict:
    """
    Insert the Timoshenko linear solution into the FvK bending equation
    (with F=0, i.e. no stretching) and check that the bending residual
    is small.

    Analytical check:
    - ΔΔw is computed via autograd on w(r) = c0·(1−r²/a²)²
    - The coupling terms are zero because F=0
    - Expected: D_eff·ΔΔw = P exactly
    """
    r_np = np.linspace(0.01 * a, 0.99 * a, N)
    r_t  = torch.tensor(r_np, dtype=torch.float64).unsqueeze(1).requires_grad_(True)

    a_t = torch.tensor(a,     dtype=torch.float64)
    c0  = torch.tensor(P * a**4 / (64.0 * D_eff), dtype=torch.float64)

    xi    = (r_t / a_t)**2
    w_sym = c0 * (1.0 - xi)**2

    # Compute biharmonic of w via autograd
    delta2_w = biharmonic(w_sym, r_t)

    # In linear regime F=0 → no coupling term
    res_bend_np = (D_eff * delta2_w - P).detach().numpy().ravel()
    rel_b       = np.abs(res_bend_np) / P

    w0_anal = float(c0)

    return {
        "max_abs_residual_bending":   float(np.max(np.abs(res_bend_np))),
        "mean_abs_residual_bending":  float(np.mean(np.abs(res_bend_np))),
        "max_rel_residual_bending":   float(np.max(rel_b)),
        "w0_analytical_um":           w0_anal * 1e6,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from laminate_properties import diaphragm_properties

    print("\nFvK Residuals — Validation")
    print("=" * 60)

    # Reference case: t1=1µm, t2=0.2µm, t3=4µm, a=400µm
    a = 400e-6
    props = diaphragm_properties(t1=1e-6, t2=0.2e-6, t3=4e-6)
    D_eff = props["D_eff"]
    C_mem = props["C_mem"]

    print(f"\n  D_eff = {D_eff:.4e} N·m")
    print(f"  C_mem = {C_mem:.4e} N/m")
    print(f"  a     = {a*1e6:.0f} µm")

    # ---- Test 1: very small pressure → linear regime ----------------------
    print("\n  Test 1: Linear regime (P = 100 Pa, << 800 Pa onset)")
    result = validate_linear_residual(D_eff, C_mem, a, P=100.0, N=200)
    print(f"    w₀(center) analytical = {result['w0_analytical_um']:.6f} µm")
    print(f"    Bending residual max  = {result['max_abs_residual_bending']:.3e} Pa  "
          f"(rel: {result['max_rel_residual_bending']:.3e})")
    assert result["max_rel_residual_bending"] < 1e-6, \
        "Linear residual too large — autograd differentiation error!"
    print(f"    ✓ Bending residual < 1e-6 × P")

    # ---- Test 2: compare central deflection with Atik formula ---------------
    print("\n  Test 2: Central deflection vs Atik at several pressures")
    from laminate_properties import spring_constants_atik
    k1, k3 = spring_constants_atik(props, a)
    print(f"    k1 = {k1:.4e} N/m,   k3 = {k3:.4e} N/m³")
    print(f"    {'P (Pa)':>10} {'w0_linear (µm)':>18} {'w_avg_Atik (µm)':>18}"
          f"  {'w0_Atik (µm)':>16}")
    for P in [100, 500, 1000, 3000, 7000, 12000]:
        w0_lin  = P * a**4 / (64.0 * D_eff) * 1e6
        # Solve Atik: P·πa² = k1·w_avg + k3·w_avg³,  w0 = 3*w_avg
        # Cubic solve
        coeffs = [k3, 0.0, k1, -P * np.pi * a**2]
        roots  = np.roots(coeffs)
        real_pos = [r.real for r in roots if abs(r.imag) < 1e-10 and r.real > 0]
        w_avg_atik = min(real_pos) if real_pos else float("nan")
        w0_atik = 3.0 * w_avg_atik * 1e6
        print(f"    {P:>10d} {w0_lin:>18.4f} {w_avg_atik*1e6:>18.4f} {w0_atik:>16.4f}")

    # ---- Test 3: non-zero F coupling term ---------------------------------
    print("\n  Test 3: Coupling term  (F'/r)·w'' + F''·(w'/r)  is non-zero")
    r_test = torch.tensor([[200e-6]], dtype=torch.float64, requires_grad=True)
    a_t    = torch.tensor(a, dtype=torch.float64)
    P_test = 5000.0
    c0     = P_test * a**4 / (64.0 * D_eff)

    # Use small F ~ Nr0 * r²/2  (mimics a constant radial membrane force)
    # Both w and F must be built from r_test so autograd can traverse the graph.
    Nr0 = torch.tensor(1.0, dtype=torch.float64)  # [N/m] small membrane force
    xi  = (r_test / a_t)**2
    w_t = torch.tensor(c0, dtype=torch.float64) * (1.0 - xi)**2
    F_t = (Nr0 / 2.0) * r_test**2   # F'/r = Nr0  (constant radial force)

    res_b, res_c = fvk_residuals(w_t, F_t, r_test, P_test, D_eff, C_mem)
    print(f"    res_bending  at r=200µm = {float(res_b):.4e} Pa")
    print(f"    res_compat   at r=200µm = {float(res_c):.4e} N/m³")
    print(f"    ✓ Coupling terms computed without error")

    print("\nFile 2 completed successfully.")
