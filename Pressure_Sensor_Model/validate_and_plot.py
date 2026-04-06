"""
validate_and_plot.py
====================
Post-training validation and plots comparing:
  1. PINN deflection profile w(r) vs Atik assumed shape
  2. C(P) curve: PINN vs Atik model vs COMSOL dataset
  3. Contact radius b(P)
  4. Sensitivity dC/dP
  5. Training history (if available)

Run after training.py has produced checkpoints/stage4_final.pt
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")    # headless rendering
import matplotlib.pyplot as plt
import torch
import pandas as pd

from laminate_properties import diaphragm_properties, spring_constants_atik
from networks import DiaphragmPINN
from capacitance import (
    compute_capacitance_pinn,
    capacitance_atik,
    contact_radius,
    G_DEFAULT, EPS0, EPS_P,
)
from training import load_dataset, records_to_tensors, T1_FIXED, T2_FIXED

PLOT_DIR      = "plots"
CKPT_PATH     = "checkpoints/stage4_final.pt"
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Calibrated gap from dataset zero-pressure capacitance
# ---------------------------------------------------------------------------
def calibrate_gap(C0_data: float, a: float, t3: float, t4: float = 0.0) -> float:
    """
    Back-calculate the effective gap from C(P=0) in the dataset.
    C0 = ε₀πa²/h  →  h = ε₀πa²/C0  →  g = h - (t3+t4)/εp
    """
    h_eff = EPS0 * np.pi * a**2 / C0_data
    g_cal = h_eff - (t3 + t4) / EPS_P
    return float(g_cal)


# ---------------------------------------------------------------------------
# Load PINN model
# ---------------------------------------------------------------------------
def load_model(ckpt_path: str = CKPT_PATH, device: str = "cpu") -> DiaphragmPINN:
    model = DiaphragmPINN(hidden_w=[64,64,64,64], hidden_F=[64,64,64,64]).to(device)
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"  Loaded checkpoint: {ckpt_path}")
    else:
        print(f"  WARNING: {ckpt_path} not found — using untrained model")
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Predict w(r) profile for a given (P, t3, a)
# ---------------------------------------------------------------------------
def predict_profile(
    model: DiaphragmPINN,
    P: float, t3: float, a: float,
    t1: float = T1_FIXED, n: int = 200,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    r_np = np.linspace(0.0, a, n)
    r_np[0] = 1e-4 * a   # avoid exact r=0 for numerical stability
    r_t  = torch.tensor(r_np, dtype=torch.float32).reshape(-1,1).to(device)
    ones = torch.ones(n, 1, dtype=torch.float32).to(device)
    with torch.no_grad():
        w_t = model.net_w(r_t, ones*P, ones*t1, ones*t3, ones*a)
    return r_np, w_t.cpu().numpy().ravel()


# ---------------------------------------------------------------------------
# Compute C(P) curve from PINN
# ---------------------------------------------------------------------------
def pinn_cp_curve(
    model: DiaphragmPINN,
    P_arr: np.ndarray,
    t3: float, a: float,
    g:  float,
    t1: float = T1_FIXED, t2: float = T2_FIXED,
    n_r: int = 300, device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    C_out = np.zeros_like(P_arr)
    b_out = np.zeros_like(P_arr)
    for i, Pi in enumerate(P_arr):
        r_np, w_np = predict_profile(model, Pi, t3, a, t1, n_r, device)
        C_out[i]   = compute_capacitance_pinn(r_np, w_np, g, t3, t2)
        b_out[i]   = contact_radius(r_np, w_np, g)
    return C_out, b_out


# ---------------------------------------------------------------------------
# Extract validation data from dataset
# ---------------------------------------------------------------------------
def get_val_curve(
    records: list[dict],
    t3_um: float = 4.0, a_um: float = 400.0,
) -> tuple[np.ndarray, np.ndarray]:
    P_list, C_list = [], []
    for r in records:
        if (abs(r["t3"] - t3_um*1e-6) < 1e-9 and
                abs(r["a"]  - a_um *1e-6) < 1e-9):
            P_list.append(r["P"])
            C_list.append(r["C_fF"])
    idx = np.argsort(P_list)
    return np.array(P_list)[idx], np.array(C_list)[idx]


# ---------------------------------------------------------------------------
# Main validation routine
# ---------------------------------------------------------------------------
def run_validation(
    xlsx_path: str = "Sensor_2D_Dataset/400um_4um.xlsx",
    ckpt_path: str = CKPT_PATH,
    device: str = "cpu",
):
    print("\nValidation & Plotting")
    print("=" * 60)

    # ---- Load data ---------------------------------------------------------
    train_records, val_records = load_dataset(xlsx_path)
    P_val, C_val_fF = get_val_curve(val_records, t3_um=4.0, a_um=400.0)

    a_val  = 400e-6
    t3_val = 4e-6
    t2_val = T2_FIXED

    # Calibrate gap from data
    C0_data = C_val_fF[P_val == 0.0][0] * 1e-15 if np.any(P_val == 0.0) else C_val_fF[0] * 1e-15
    g_cal   = calibrate_gap(C0_data, a_val, t3_val)
    print(f"\n  Calibrated gap g = {g_cal*1e6:.3f} µm  "
          f"(dataset C₀ = {C0_data*1e15:.2f} fF)")

    # ---- Load model --------------------------------------------------------
    model = load_model(ckpt_path, device)

    # ---- Laminate properties -----------------------------------------------
    props = diaphragm_properties(T1_FIXED, t2_val, t3_val)
    D_eff = props["D_eff"]
    A_eff = props["A_eff"]
    nu_eff = props["nu_eff"]

    # ---- C(P) curves -------------------------------------------------------
    P_plot = np.linspace(0, 14000, 141)

    print("  Computing PINN C(P)...")
    C_pinn, b_pinn = pinn_cp_curve(
        model, P_plot, t3_val, a_val, g_cal, n_r=300, device=device)

    print("  Computing Atik C(P)...")
    C_atik = capacitance_atik(
        P_plot, a_val, D_eff, A_eff, nu_eff,
        g=g_cal, t3=t3_val, t2=t2_val)

    # ---- Sensitivity dC/dP -------------------------------------------------
    dCdP_pinn = np.gradient(C_pinn, P_plot) * 1e15 / 1e3   # fF/kPa
    dCdP_atik = np.gradient(C_atik, P_plot) * 1e15 / 1e3

    # ---- RMSE on validation set --------------------------------------------
    C_pinn_val = np.interp(P_val, P_plot, C_pinn) * 1e15
    rmse_pinn  = np.sqrt(np.mean((C_pinn_val - C_val_fF)**2))
    C_atik_val = np.interp(P_val, P_plot, C_atik) * 1e15
    rmse_atik  = np.sqrt(np.mean((C_atik_val - C_val_fF)**2))

    print(f"\n  Validation RMSE (t3=4µm, a=400µm):")
    print(f"    PINN:  {rmse_pinn:.2f} fF")
    print(f"    Atik:  {rmse_atik:.2f} fF")

    # ---- Deflection profiles at several pressures --------------------------
    print("\n  Generating deflection profile plot...")
    r_lin = np.linspace(0, a_val, 300)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("PINN vs Atik Model — Diaphragm (t1=1µm, t2=0.2µm, t3=4µm, a=400µm)",
                 fontsize=13)

    # ---- Panel 1: deflection profiles at P=500, 3000, 8000 Pa --------------
    ax = axes[0, 0]
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, 3))
    from laminate_properties import spring_constants_atik
    k1, k3 = spring_constants_atik(props, a_val)

    for Pi, col in zip([500, 3000, 8000], colors):
        _, w_pinn  = predict_profile(model, Pi, t3_val, a_val, n=300, device=device)
        coeffs     = [k3, 0.0, k1, -Pi * np.pi * a_val**2]
        roots_r    = np.roots(coeffs)
        rp         = [r.real for r in roots_r if abs(r.imag)<1e-10 and r.real>0]
        w_avg_atik = min(rp) if rp else 0.0
        w0_atik    = 3.0 * w_avg_atik
        xi_lin     = (r_lin / a_val)**2
        w_atik_lin = w0_atik * (1.0 - xi_lin)**2

        r_plot = np.linspace(0, a_val * 1e6, 300)  # µm
        ax.plot(r_plot, w_pinn * 1e6, color=col, lw=2,
                label=f"PINN P={Pi} Pa")
        ax.plot(r_plot, w_atik_lin * 1e6, color=col, lw=2, ls="--",
                label=f"Atik P={Pi} Pa")

    ax.axhline(g_cal * 1e6, color="k", ls=":", lw=1, alpha=0.5, label="gap g")
    ax.set_xlabel("r [µm]")
    ax.set_ylabel("w [µm]")
    ax.set_title("Deflection profile w(r)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim([0, a_val * 1e6])
    ax.set_ylim(bottom=0)
    ax.invert_yaxis()

    # ---- Panel 2: C(P) curve -----------------------------------------------
    ax = axes[0, 1]
    ax.plot(P_plot / 1000, C_pinn * 1e15, "b-",  lw=2, label="PINN")
    ax.plot(P_plot / 1000, C_atik * 1e15, "r--", lw=2, label="Atik model")
    ax.scatter(P_val / 1000, C_val_fF, s=15, color="k", zorder=5, label="COMSOL data")
    ax.set_xlabel("Pressure [kPa]")
    ax.set_ylabel("Capacitance [fF]")
    ax.set_title(f"C(P)  |  RMSE: PINN={rmse_pinn:.1f} fF, Atik={rmse_atik:.1f} fF")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- Panel 3: Error in C(P) -------------------------------------------
    ax = axes[0, 2]
    err_pinn = (C_pinn_val - C_val_fF)
    err_atik = (C_atik_val - C_val_fF)
    ax.plot(P_val / 1000, err_pinn, "b-",  lw=1.5, label=f"PINN (RMSE={rmse_pinn:.1f})")
    ax.plot(P_val / 1000, err_atik, "r--", lw=1.5, label=f"Atik (RMSE={rmse_atik:.1f})")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Pressure [kPa]")
    ax.set_ylabel("ΔC [fF]")
    ax.set_title("C(P) error vs COMSOL data")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- Panel 4: Contact radius b(P) -------------------------------------
    ax = axes[1, 0]
    b_atik_arr = []
    for Pi in P_plot:
        coeffs = [k3, 0.0, k1, -Pi * np.pi * a_val**2]
        roots_r = np.roots(coeffs)
        rp = [r.real for r in roots_r if abs(r.imag)<1e-10 and r.real>0]
        if rp:
            w0 = 3.0 * min(rp)
            b_at = a_val * np.sqrt(max(0.0, 1.0 - np.sqrt(g_cal / w0))) if w0 > g_cal else 0.0
        else:
            b_at = 0.0
        b_atik_arr.append(b_at)
    b_atik_arr = np.array(b_atik_arr)

    ax.plot(P_plot / 1000, b_pinn * 1e6,    "b-",  lw=2, label="PINN")
    ax.plot(P_plot / 1000, b_atik_arr * 1e6, "r--", lw=2, label="Atik")
    ax.set_xlabel("Pressure [kPa]")
    ax.set_ylabel("Contact radius b [µm]")
    ax.set_title("Touch-mode contact radius b(P)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- Panel 5: Sensitivity dC/dP ----------------------------------------
    ax = axes[1, 1]
    ax.plot(P_plot / 1000, dCdP_pinn, "b-",  lw=2, label="PINN")
    ax.plot(P_plot / 1000, dCdP_atik, "r--", lw=2, label="Atik")
    ax.set_xlabel("Pressure [kPa]")
    ax.set_ylabel("Sensitivity dC/dP [fF/kPa]")
    ax.set_title("Pressure sensitivity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="k", lw=0.5)

    # ---- Panel 6: C(P) for multiple radii (PINN generalisation) -----------
    ax = axes[1, 2]
    for a_um, col_idx in zip([300, 350, 400, 450, 500], range(5)):
        a_i   = a_um * 1e-6
        P_data, C_data_i = get_val_curve(train_records + val_records,
                                          t3_um=4.0, a_um=float(a_um))
        col = plt.cm.tab10(col_idx / 10)
        ax.scatter(P_data / 1000, C_data_i, s=8, color=col, alpha=0.5)

        C_pinn_i, _ = pinn_cp_curve(
            model, P_plot, t3_val, a_i,
            calibrate_gap(C_data_i[0] * 1e-15, a_i, t3_val),
            n_r=200, device=device,
        )
        ax.plot(P_plot / 1000, C_pinn_i * 1e15, color=col, lw=1.5,
                label=f"a={a_um}µm")

    ax.set_xlabel("Pressure [kPa]")
    ax.set_ylabel("Capacitance [fF]")
    ax.set_title("PINN generalisation: all radii (t3=4µm)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "validation_summary.png")
    plt.savefig(out_path, dpi=150)
    print(f"\n  Saved: {out_path}")
    plt.close()

    # ---- Summary table ----------------------------------------------------
    print("\n  Summary (validation set: t3=4µm, a=400µm):")
    print(f"  {'P (kPa)':>10} {'C_data (fF)':>14} {'C_PINN (fF)':>14} "
          f"{'C_Atik (fF)':>14} {'PINN err':>10} {'Atik err':>10}")
    for P_i, Cd, Cp, Ca in zip(
        P_val[::10], C_val_fF[::10], C_pinn_val[::10], C_atik_val[::10]
    ):
        print(f"  {P_i/1000:>10.1f} {Cd:>14.2f} {Cp:>14.2f} "
              f"{Ca:>14.2f} {Cp-Cd:>+10.2f} {Ca-Cd:>+10.2f}")

    return {
        "P": P_val, "C_data": C_val_fF,
        "C_pinn": C_pinn_val, "C_atik": C_atik_val,
        "rmse_pinn": rmse_pinn, "rmse_atik": rmse_atik,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = run_validation(device=device)
    print("\nFile 7 completed successfully.")
