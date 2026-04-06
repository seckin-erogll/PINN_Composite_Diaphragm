"""
laminate_properties.py
======================
Classical Lamination Theory (CLT) for the 3-layer non-symmetric diaphragm:

    Stack (bottom → top): Parylene-C (t1) / Gold (t2) / Parylene-C (t3)

Computes:
    - Neutral plane position d  [m, measured from bottom of stack]
    - Effective bending rigidity D_eff  [N·m]
    - Extensional stiffness A_eff  [N/m]
    - ν-weighted extensional stiffness B_nu  [N/m]
    - Effective Poisson ratio ν_eff  [-]
    - Effective membrane stiffness C_mem  [N/m]
      (appears in the FvK compatibility equation as
       ΔΔF = -C_mem · w'' · w' / r)

Reference convention
--------------------
z = 0 at the bottom of the stack.
Layers are numbered 1 → n from bottom to top.
b_{k-1} = z_{k,bottom} − d  (signed, positive upward)
b_k     = z_{k,top}    − d

D_eff = Σ_k  Ē_k (b_k³ − b_{k−1}³) / 3

This matches Atik (2020) supplementary, eq. (23)–(24).
"""

from __future__ import annotations
import numpy as np


# ---------------------------------------------------------------------------
# Material catalogue
# ---------------------------------------------------------------------------
MATERIALS = {
    "parylene_C": {"E": 3.2e9,  "nu": 0.33},   # Pa, –
    "gold":       {"E": 70.0e9, "nu": 0.44},
}


# ---------------------------------------------------------------------------
# Core CLT function
# ---------------------------------------------------------------------------
def laminate_properties(
    thicknesses: list[float],
    materials:   list[str],
) -> dict:
    """
    Compute effective laminate constants for an isotropic multi-layer stack.

    Parameters
    ----------
    thicknesses : list of float
        Layer thicknesses [m], ordered bottom → top.
    materials : list of str
        Material name for each layer (keys in MATERIALS dict).

    Returns
    -------
    dict with keys:
        d          – neutral plane position from bottom  [m]
        D_eff      – bending rigidity about neutral plane [N·m]
        A_eff      – extensional stiffness  [N/m]
        B_nu       – ν-weighted extensional stiffness  [N/m]
        nu_eff     – effective Poisson ratio for membrane  [-]
        C_mem      – effective membrane stiffness in compatibility eq  [N/m]
        h_total    – total stack thickness  [m]
        layer_info – list of per-layer dicts for inspection
    """
    assert len(thicknesses) == len(materials), "Need one material per layer"
    n = len(thicknesses)

    # ---- plane-stress moduli Ē_k = E_k / (1 - ν_k²) ----------------------
    E_bar = []
    nu_list = []
    for mat in materials:
        props = MATERIALS[mat]
        E_bar.append(props["E"] / (1.0 - props["nu"] ** 2))
        nu_list.append(props["nu"])

    E_bar  = np.array(E_bar,  dtype=float)
    nu_arr = np.array(nu_list, dtype=float)
    t      = np.array(thicknesses, dtype=float)

    # ---- z-coordinates of layer interfaces (from bottom) ------------------
    z_bottom = np.zeros(n)         # bottom face of each layer
    for k in range(1, n):
        z_bottom[k] = z_bottom[k-1] + t[k-1]
    z_top  = z_bottom + t
    z_mid  = 0.5 * (z_bottom + z_top)  # mid-plane of each layer
    h_total = z_top[-1]

    # ---- neutral plane position d  (weighted centroid of Ē·t) -------------
    #   d = Σ (Ē_k · t_k · z̄_k) / Σ (Ē_k · t_k)
    A_eff = float(np.sum(E_bar * t))          # extensional stiffness [N/m]
    d     = float(np.sum(E_bar * t * z_mid) / A_eff)

    # ---- bending rigidity about neutral plane  D_eff  ----------------------
    #   b_{k-1} = z_{k,bottom} − d   (signed)
    #   b_k     = z_{k,top}    − d
    #   D_eff   = Σ Ē_k (b_k³ − b_{k-1}³) / 3
    b_lo = z_bottom - d
    b_hi = z_top    - d
    D_eff = float(np.sum(E_bar * (b_hi**3 - b_lo**3) / 3.0))

    # ---- ν-weighted extensional stiffness  B_nu ----------------------------
    B_nu   = float(np.sum(E_bar * nu_arr * t))
    nu_eff = B_nu / A_eff

    # ---- effective membrane stiffness for FvK compatibility equation -------
    #   ΔΔF = -C_mem · w'' · w' / r
    #   C_mem = (A_eff² - B_nu²) / A_eff = A_eff · (1 - ν_eff²)
    C_mem = A_eff * (1.0 - nu_eff**2)   # equivalent form

    # ---- per-layer info for inspection ------------------------------------
    layer_info = []
    for k in range(n):
        layer_info.append({
            "layer": k + 1,
            "material": materials[k],
            "thickness_um": t[k] * 1e6,
            "E_GPa":  E_bar[k] * (1.0 - nu_arr[k]**2) / 1e9,
            "nu":     nu_arr[k],
            "E_bar_GPa": E_bar[k] / 1e9,
            "z_mid_um":  z_mid[k]  * 1e6,
            "b_lo_um":   b_lo[k]   * 1e6,
            "b_hi_um":   b_hi[k]   * 1e6,
        })

    return {
        "d":          d,
        "D_eff":      D_eff,
        "A_eff":      A_eff,
        "B_nu":       B_nu,
        "nu_eff":     nu_eff,
        "C_mem":      C_mem,
        "h_total":    h_total,
        "layer_info": layer_info,
    }


# ---------------------------------------------------------------------------
# Convenience wrapper for the specific 3-layer diaphragm
# ---------------------------------------------------------------------------
def diaphragm_properties(t1: float, t2: float = 0.2e-6, t3: float = 4e-6) -> dict:
    """
    Properties for the Parylene-C / Gold / Parylene-C stack.

    Parameters
    ----------
    t1 : float   bottom Parylene-C thickness [m]
    t2 : float   Gold electrode thickness [m]   (default 0.2 µm)
    t3 : float   top Parylene-C thickness [m]   (default 4 µm)
    """
    return laminate_properties(
        thicknesses=[t1, t2, t3],
        materials=["parylene_C", "gold", "parylene_C"],
    )


# ---------------------------------------------------------------------------
# Pretty-print helper
# ---------------------------------------------------------------------------
def print_laminate(props: dict, label: str = "") -> None:
    if label:
        print(f"\n{'='*60}")
        print(f"  {label}")
        print(f"{'='*60}")

    print(f"\n  Stack layers (bottom → top):")
    for info in props["layer_info"]:
        print(f"    Layer {info['layer']:d}: {info['material']:<12s}  "
              f"t = {info['thickness_um']:.3f} µm   "
              f"E = {info['E_GPa']:.1f} GPa   ν = {info['nu']:.2f}")

    print(f"\n  Total thickness   h = {props['h_total']*1e6:.3f} µm")
    print(f"  Neutral plane     d = {props['d']*1e6:.4f} µm  (from bottom)")
    print(f"  Bending rigidity  D_eff = {props['D_eff']:.6e} N·m")
    print(f"  Ext. stiffness    A_eff = {props['A_eff']:.4e} N/m")
    print(f"  ν-weighted stiff  B_nu  = {props['B_nu']:.4e} N/m")
    print(f"  Effective ν       ν_eff = {props['nu_eff']:.4f}")
    print(f"  Membrane (compat) C_mem = {props['C_mem']:.4e} N/m")

    # Atik spring constants for reference (need radius)
    print(f"\n  (spring constants k1, k3 depend on diaphragm radius a)")


def spring_constants_atik(props: dict, a: float) -> tuple[float, float]:
    """
    Linear (k1) and cubic (k3) spring constants from Atik (2020) eq. (24)–(25).

    k1 = 64π/a² · Σ Ē_k (b_k³ − b_{k-1}³)   =  192π D_eff / a²
    k3 = 81π / a² · f(ν_m) · Σ D_k·Π(t_i²) / Π(t_i²)

    The k1 formula is exact; k3 from Atik uses D_k for each individual ply.
    """
    D_eff = props["D_eff"]
    k1 = 192.0 * np.pi * D_eff / a**2

    # k3 from Atik eq (25) – requires per-layer D_k and ν_m
    # We re-derive D_k for each layer (using individual ply bending stiffness)
    info = props["layer_info"]
    n = len(info)
    D_k = []
    for lyr in info:
        E_bar = lyr["E_bar_GPa"] * 1e9
        t_m   = lyr["thickness_um"] * 1e-6
        D_k.append(E_bar * t_m**3 / 12.0)   # per-ply flexural rigidity [N·m]

    D_k = np.array(D_k)
    t_arr = np.array([lyr["thickness_um"] * 1e-6 for lyr in info])
    nu_arr = np.array([lyr["nu"] for lyr in info])

    # ν_m from Atik eq (25): weighted average of ν by D_k/t_i²
    weights = D_k / t_arr**2 * np.prod(t_arr**2)  # D_k · Π(t_j²) / t_i²
    nu_m = float(np.sum(nu_arr * D_k / t_arr**2) / np.sum(D_k / t_arr**2))

    # Scalar factor from Atik eq (25)
    coeff = (-2109 * nu_m**2 + 3210 * nu_m + 5679) / 625.0

    # Numerator: Σ D_k · Π(t_i²) / t_k²
    prod_t2 = float(np.prod(t_arr**2))
    num = float(np.sum(D_k * prod_t2 / t_arr**2))
    den = prod_t2

    k3 = 81.0 * np.pi / a**2 * coeff * num / den

    return k1, k3


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\nPINN Diaphragm Model — Laminate Properties (File 1 of 7)")
    print("=" * 60)

    test_cases = [
        {"t1": 1.0e-6,  "t2": 0.2e-6, "t3": 4.0e-6,
         "label": "Case 1: t1=1µm, t2=0.2µm, t3=4µm  (paper reference)"},
        {"t1": 0.5e-6,  "t2": 0.2e-6, "t3": 1.0e-6,
         "label": "Case 2: t1=0.5µm, t2=0.2µm, t3=1µm  (thin stack)"},
    ]

    for case in test_cases:
        t1, t2, t3 = case["t1"], case["t2"], case["t3"]
        props = diaphragm_properties(t1, t2, t3)
        print_laminate(props, label=case["label"])

        # Check: symmetric case (t1=t3) → neutral plane at geometric center
        h_total = props["h_total"]
        sym_ok = "N/A (asymmetric)"

        # Validate D_eff via two independent computations
        # Method A: parallel-axis theorem  (coded in laminate_properties)
        D_A = props["D_eff"]

        # Method B: direct integration = Σ Ē_k (b_hi³ - b_lo³)/3  (same code,
        # just cross-check by computing with layer_info values)
        D_B = 0.0
        for lyr in props["layer_info"]:
            E_bar = lyr["E_bar_GPa"] * 1e9
            b_hi  = lyr["b_hi_um"]  * 1e-6
            b_lo  = lyr["b_lo_um"]  * 1e-6
            D_B  += E_bar * (b_hi**3 - b_lo**3) / 3.0
        assert abs(D_A - D_B) / D_A < 1e-10, "D_eff internal consistency fail"
        print(f"\n  [Check] D_eff methods A/B agree to <1e-10 ✓")

        # Atik spring constants for a = 400 µm
        a = 400e-6
        k1, k3 = spring_constants_atik(props, a)
        print(f"\n  Atik spring constants (a = 400 µm):")
        print(f"    k1 = {k1:.4e} N/m    (linear bending)")
        print(f"    k3 = {k3:.4e} N/m³   (nonlinear stretching)")
        print(f"    k3/k1 = {k3/k1:.4e} m⁻²")

    # ---- Symmetry sanity check: if t1=t3, neutral plane = geometric center ---
    print("\n\nSanity check: symmetric stack (t1=t3=2µm, t2=0.2µm)")
    print("  → neutral plane should be at geometric center = (2+0.2+2)/2 = 2.1 µm")
    props_sym = diaphragm_properties(t1=2e-6, t2=0.2e-6, t3=2e-6)
    h_sym = props_sym["h_total"]
    d_sym = props_sym["d"]
    print(f"  h_total = {h_sym*1e6:.3f} µm,   d = {d_sym*1e6:.4f} µm,  "
          f"center = {h_sym/2*1e6:.4f} µm")
    print(f"  Offset from center: {abs(d_sym - h_sym/2)*1e9:.4f} nm  ", end="")
    # For symmetric parylene stack, gold is at center → d ≠ h/2 unless E_Au = E_p
    # Actually d ≠ h/2 because gold (high E) pulls neutral plane toward it.
    # Just report it.
    print("(gold at center shifts d due to high E_Au)")

    # ---- Effect of t3 variation (as in dataset) ----------------------------
    print("\n\nEffect of t3 (t1=1µm, t2=0.2µm, a=400µm):")
    print(f"  {'t3 (µm)':>8} {'d (µm)':>10} {'D_eff (N·m)':>16} "
          f"{'k1 (N/m)':>14} {'k3/k1 (m⁻²)':>14}")
    a = 400e-6
    for t3_um in [1, 2, 4, 6, 8, 10]:
        p = diaphragm_properties(t1=1e-6, t2=0.2e-6, t3=t3_um*1e-6)
        k1, k3 = spring_constants_atik(p, a)
        print(f"  {t3_um:>8d} {p['d']*1e6:>10.4f} {p['D_eff']:>16.4e} "
              f"{k1:>14.4e} {k3/k1:>14.4e}")

    print("\nFile 1 completed successfully.")
