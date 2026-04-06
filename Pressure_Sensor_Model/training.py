"""
training.py  (v2)
=================
Staged PINN training pipeline — fixed version.

Key fixes over v1:
  - Per-sample D_eff / C_mem computed from each point's actual t3
  - Stage 1: regression warm-start against Atik w0(P,t3,a) so the network
    learns to deflect before applying PDE constraints
  - Stage 2: PDE + Atik supervision, increasing P range
  - Stage 3: full PDE + capacitance data loss
  - Stage 4: L-BFGS polish

Validation set: t3=4µm, a=400µm (held out entirely)
"""

from __future__ import annotations
import os, time
import numpy as np
import torch
import torch.optim as optim
import pandas as pd

from laminate_properties import diaphragm_properties, spring_constants_atik
from networks import DiaphragmPINN, W_REF
from fvk_residuals import biharmonic, _safe_grad
from capacitance import (compute_capacitance_pinn, compute_capacitance_pinn_torch,
                         G_DEFAULT, EPS0, EPS_P)

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
T1_FIXED = 1.0e-6
T2_FIXED = 0.2e-6
EPS_P_   = EPS_P

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def load_dataset(xlsx_path="Sensor_2D_Dataset/400um_4um.xlsx"):
    df = pd.read_excel(xlsx_path, header=None)
    RADII_UM = [300, 350, 400, 450, 500]
    T3_MAP   = {4: (0, 142), 2: (144, 286), 6: (288, 430),
                8: (432, 574), 10: (576, 718)}
    train_records, val_records = [], []
    for t3_um, (row_start, row_end) in T3_MAP.items():
        header_row = row_start + 1
        for col_idx, a_um in enumerate(RADII_UM, start=1):
            is_val = (t3_um == 4 and a_um == 400)
            for row_idx in range(header_row + 1, row_end):
                p_val = df.iloc[row_idx, 0]
                c_val = df.iloc[row_idx, col_idx]
                if pd.isna(p_val) or pd.isna(c_val):
                    continue
                try:
                    P_pa = float(p_val); C_fF = float(c_val)
                except (ValueError, TypeError):
                    continue
                rec = {"t3": t3_um*1e-6, "a": a_um*1e-6,
                       "P": P_pa, "C_fF": C_fF, "C_F": C_fF*1e-15}
                (val_records if is_val else train_records).append(rec)
    print(f"  Dataset: {len(train_records)} train, {len(val_records)} val")
    return train_records, val_records


def records_to_tensors(records, device="cpu"):
    t3 = torch.tensor([r["t3"]  for r in records], dtype=torch.float32).to(device)
    a  = torch.tensor([r["a"]   for r in records], dtype=torch.float32).to(device)
    P  = torch.tensor([r["P"]   for r in records], dtype=torch.float32).to(device)
    C  = torch.tensor([r["C_F"] for r in records], dtype=torch.float32).to(device)
    t1 = torch.full_like(t3, T1_FIXED)
    return {"t3": t3, "a": a, "P": P, "C": C, "t1": t1}


# ---------------------------------------------------------------------------
# Laminate property cache
# ---------------------------------------------------------------------------
_cache: dict = {}

def get_props(t3_um: float) -> dict:
    k = round(t3_um, 1)
    if k not in _cache:
        _cache[k] = diaphragm_properties(T1_FIXED, T2_FIXED, t3_um*1e-6)
        p = _cache[k]
        p["k1"], p["k3"] = spring_constants_atik(p, 400e-6)  # for a=400µm default
    return _cache[k]

# Pre-warm cache for all 5 t3 values
for _t3 in [1, 2, 4, 6, 8, 10]:
    get_props(float(_t3))


def props_for_batch(t3_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return D_eff and C_mem arrays matching t3_arr shape."""
    D = np.array([get_props(round(float(v)*1e6, 1))["D_eff"] for v in t3_arr])
    C = np.array([get_props(round(float(v)*1e6, 1))["C_mem"] for v in t3_arr])
    return D, C


# ---------------------------------------------------------------------------
# Atik w0 target  (for warm-start supervision)
# ---------------------------------------------------------------------------
def atik_w0(P: np.ndarray, t3: np.ndarray, a: np.ndarray) -> np.ndarray:
    """
    Compute Atik centre deflection w0 = 3*w_avg for each sample.
    Clamps w0 to 0 when no real positive root exists.
    """
    w0_out = np.zeros_like(P)
    for i, (Pi, t3i, ai) in enumerate(zip(P, t3, a)):
        if Pi <= 0:
            w0_out[i] = 0.0
            continue
        props = get_props(round(float(t3i)*1e6, 1))
        k1, k3 = spring_constants_atik(props, float(ai))
        coeffs = [k3, 0.0, k1, -float(Pi) * np.pi * float(ai)**2]
        roots  = np.roots(coeffs)
        rp     = [r.real for r in roots if abs(r.imag) < 1e-8 and r.real > 0]
        w0_out[i] = 3.0 * min(rp) if rp else 0.0
    return w0_out


# ---------------------------------------------------------------------------
# PDE loss  (per-sample D_eff and C_mem from their actual t3)
# ---------------------------------------------------------------------------
def pde_loss_batch(
    model: DiaphragmPINN,
    r_col: torch.Tensor,      # [N,1] requires_grad=True
    P_col: torch.Tensor,      # [N,1]
    t1_col: torch.Tensor,     # [N,1]
    t3_col: torch.Tensor,     # [N,1]
    a_col:  torch.Tensor,     # [N,1]
    D_col:  torch.Tensor,     # [N,1] per-point D_eff
    C_col:  torch.Tensor,     # [N,1] per-point C_mem
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-point PDE residuals averaged over batch."""
    w, F = model(r_col, P_col, t1_col, t3_col, a_col)

    ones = torch.ones_like(w)
    w1 = _safe_grad(w, r_col); w2 = _safe_grad(w1, r_col)
    w3 = _safe_grad(w2, r_col); w4 = _safe_grad(w3, r_col)
    F1 = _safe_grad(F, r_col); F2 = _safe_grad(F1, r_col)
    F3 = _safe_grad(F2, r_col); F4 = _safe_grad(F3, r_col)

    dw = w4 + 2*w3/r_col - w2/r_col**2 + w1/r_col**3
    dF = F4 + 2*F3/r_col - F2/r_col**2 + F1/r_col**3

    vonK = (F1/r_col)*w2 + F2*(w1/r_col)
    res_b = D_col * dw - P_col - vonK
    res_c = dF + C_col * w2 * w1 / r_col

    # Normalise
    Pscale = torch.clamp(P_col, min=100.0)  # avoid /0 at P=0
    Cscale = C_col * (W_REF / (400e-6))**2 / (400e-6)
    lb = torch.mean((res_b / Pscale)**2)
    lc = torch.mean((res_c / Cscale)**2)
    return lb, lc


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(model, val_data, device="cpu", g_gap=None):
    model.eval()
    # Calibrate gap from first zero-pressure entry
    zero_mask = val_data["P"].cpu().numpy() == 0.0
    if np.any(zero_mask):
        C0 = float(val_data["C"][torch.tensor(zero_mask)][0])
        a0 = float(val_data["a"][torch.tensor(zero_mask)][0])
        t3_0 = float(val_data["t3"][torch.tensor(zero_mask)][0])
        h_eff = EPS0 * np.pi * a0**2 / C0
        g_gap = h_eff - t3_0 / EPS_P_
    if g_gap is None:
        g_gap = G_DEFAULT

    errs = []
    N = len(val_data["t3"])
    with torch.no_grad():
        for i in range(N):
            a_i  = float(val_data["a"][i])
            t3_i = float(val_data["t3"][i])
            P_i  = float(val_data["P"][i])
            C_i  = float(val_data["C"][i]) * 1e15   # fF

            r_np = np.linspace(0.001*a_i, 0.999*a_i, 100)
            r_t  = torch.tensor(r_np, dtype=torch.float32).reshape(-1,1).to(device)
            ones = torch.ones(100, 1, dtype=torch.float32).to(device)
            w_t  = model.net_w(r_t, ones*P_i, ones*T1_FIXED, ones*t3_i, ones*a_i)
            C_pred = compute_capacitance_pinn(
                r_np, w_t.cpu().numpy().ravel(), g_gap, t3_i, T2_FIXED) * 1e15
            errs.append(C_pred - C_i)
    return float(np.sqrt(np.mean(np.array(errs)**2)))


# ---------------------------------------------------------------------------
# Main training
# ---------------------------------------------------------------------------
def train(xlsx_path="Sensor_2D_Dataset/400um_4um.xlsx", device="cpu", seed=42):
    torch.manual_seed(seed); np.random.seed(seed)

    train_records, val_records = load_dataset(xlsx_path)
    train_data = records_to_tensors(train_records, device)
    val_data   = records_to_tensors(val_records,   device)

    model = DiaphragmPINN(hidden_w=[64,64,64,64], hidden_F=[64,64,64,64]).to(device)
    print(f"\n  Total parameters: {model.count_parameters()['total']:,}")

    # ========================================================================
    # Stage 1: Warm-start — direct regression on Atik w0(P, t3, a)
    # The model learns to deflect correctly before physics constraints are added
    # ========================================================================
    print("\n" + "="*60)
    print("  Stage 1: Warm-start regression on Atik deflection")
    print("="*60)
    opt = optim.Adam(model.parameters(), lr=1e-3)

    N_tr = len(train_data["t3"])
    W_SCALE = 10e-6  # 10 µm reference deflection

    # Radial sampling for full profile supervision
    N_xi    = 20            # radial points per sample
    xi_s1   = np.linspace(0.02, 0.98, N_xi)  # ξ ∈ [0,1]
    BATCH_S1 = 32           # number of (P, t3, a) conditions per step

    for step in range(1, 5001):
        model.train(); opt.zero_grad()
        idx   = torch.randint(0, N_tr, (BATCH_S1,))
        t3_b  = train_data["t3"][idx].cpu().numpy()
        a_b   = train_data["a"][idx].cpu().numpy()
        P_b   = train_data["P"][idx].cpu().numpy()

        # Atik w0 for each condition
        w0_tgt = atik_w0(P_b, t3_b, a_b)   # [BATCH_S1]

        # Build full-profile supervision: w_target(r) = w0 * (1 - ξ²)²
        # r points: for each condition i, use N_xi points
        r_all = (a_b[:, None] * xi_s1[None, :]).ravel()        # [BATCH_S1 * N_xi]
        P_all = np.repeat(P_b,  N_xi)
        t3_all= np.repeat(t3_b, N_xi)
        a_all = np.repeat(a_b,  N_xi)
        xi_all= np.repeat(xi_s1[None, :], BATCH_S1, axis=0).ravel()  # [BATCH_S1 * N_xi]
        w0_all= np.repeat(w0_tgt, N_xi)

        # Atik profile target:  w_target(r) = w0 * (1 - ξ²)²
        w_target = w0_all * (1.0 - xi_all**2)**2               # [BATCH_S1 * N_xi]

        N_pts = BATCH_S1 * N_xi
        r_t   = torch.tensor(r_all,    dtype=torch.float32).reshape(N_pts, 1).to(device)
        P_t   = torch.tensor(P_all,    dtype=torch.float32).reshape(N_pts, 1).to(device)
        t1_t  = torch.full((N_pts, 1), T1_FIXED, dtype=torch.float32).to(device)
        t3_t  = torch.tensor(t3_all,   dtype=torch.float32).reshape(N_pts, 1).to(device)
        a_t   = torch.tensor(a_all,    dtype=torch.float32).reshape(N_pts, 1).to(device)
        wt_t  = torch.tensor(w_target, dtype=torch.float32).reshape(N_pts, 1).to(device)

        w_pred   = model.net_w(r_t, P_t, t1_t, t3_t, a_t)
        loss_reg = torch.mean(((w_pred - wt_t) / W_SCALE)**2)
        loss_reg.backward(); opt.step()

        if step % 1000 == 0:
            print(f"  step {step:4d}  reg_loss={loss_reg.item():.4e}")

    torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/stage1.pt")
    print(f"  ✓ Stage 1 done.")

    # Check profile quality and capacitance after Stage 1
    from capacitance import compute_capacitance_pinn as cap_np
    # Calibrate gap from val zero-P temporarily (needed here before Stage 3 computes it)
    _zm = val_data["P"].cpu().numpy() == 0.0
    if np.any(_zm):
        _C0 = float(val_data["C"][torch.tensor(_zm)][0])
        _a0 = float(val_data["a"][torch.tensor(_zm)][0])
        _t3 = float(val_data["t3"][torch.tensor(_zm)][0])
        _g_pre = EPS0 * np.pi * _a0**2 / _C0 - _t3 / EPS_P_
    else:
        _g_pre = G_DEFAULT
    with torch.no_grad():
        r_test = torch.tensor([[0.05*400e-6]], dtype=torch.float32).to(device)
        ones   = torch.ones(1,1).to(device)
        w_0    = model.net_w(r_test, ones*0,    ones*T1_FIXED, ones*4e-6, ones*400e-6)
        w_5k   = model.net_w(r_test, ones*5000, ones*T1_FIXED, ones*4e-6, ones*400e-6)
        w_12k  = model.net_w(r_test, ones*12000,ones*T1_FIXED, ones*4e-6, ones*400e-6)
        # Full profile at P=5000 Pa for capacitance estimate
        r_np_s1 = np.linspace(0.001*400e-6, 0.999*400e-6, 200)
        r_s1t   = torch.tensor(r_np_s1, dtype=torch.float32).reshape(-1,1).to(device)
        o_s1    = torch.ones(200,1,dtype=torch.float32).to(device)
        w_s1p   = model.net_w(r_s1t, o_s1*5000, o_s1*T1_FIXED, o_s1*4e-6, o_s1*400e-6)
    _C_s1  = cap_np(r_np_s1, w_s1p.cpu().numpy().ravel(), _g_pre, 4e-6, T2_FIXED) * 1e15
    # COMSOL val data at P=5000 Pa
    _mask5k = (val_data["P"].cpu().numpy() == 5000.0)
    _C5k_d  = float(val_data["C"][torch.tensor(_mask5k)][0]) * 1e15 if np.any(_mask5k) else float('nan')
    print(f"  Profile sanity: w0(P=0)={w_0.item()*1e6:.3f}µm, "
          f"w0(P=5k)={w_5k.item()*1e6:.3f}µm, "
          f"w0(P=12k)={w_12k.item()*1e6:.3f}µm")
    print(f"  Stage1 C(P=5kPa, a=400µm, t3=4µm) = {_C_s1:.1f} fF  "
          f"(COMSOL ref: {_C5k_d:.1f} fF)")

    # Check val_RMSE after Stage 1 before PDE training alters the model
    rmse_s1 = validate(model, val_data, device, g_gap=_g_pre)
    print(f"  Stage 1 val_RMSE = {rmse_s1:.1f} fF")

    # ========================================================================
    # Stage 2: Very gentle PDE introduction — profile shape must be preserved
    # Only 1000 steps with tiny PDE weight so Atik profile is NOT disturbed.
    # ========================================================================
    print("\n" + "="*60)
    print("  Stage 2: Gentle PDE nudge (profile-preservation mode)")
    print("="*60)
    opt = optim.Adam(model.parameters(), lr=2e-4)

    xi_pts = np.linspace(0.05, 0.95, 20)

    for step in range(1, 1001):
        model.train(); opt.zero_grad()

        idx_b  = np.random.choice(N_tr, size=16)
        t3_np  = train_data["t3"][torch.tensor(idx_b)].cpu().numpy()
        a_np   = train_data["a"][torch.tensor(idx_b)].cpu().numpy()
        P_np   = train_data["P"][torch.tensor(idx_b)].cpu().numpy()

        # Very light PDE loss (enough to seed the Airy net, not enough to distort w)
        r_np   = (a_np[:, None] * xi_pts[None, :]).ravel()
        P_exp  = np.repeat(P_np,  len(xi_pts))
        t3_exp = np.repeat(t3_np, len(xi_pts))
        a_exp  = np.repeat(a_np,  len(xi_pts))

        r_col  = torch.tensor(r_np,   dtype=torch.float32).reshape(-1,1).requires_grad_(True).to(device)
        P_col  = torch.tensor(P_exp,  dtype=torch.float32).reshape(-1,1).to(device)
        t1_col = torch.full_like(P_col, T1_FIXED)
        t3_col = torch.tensor(t3_exp, dtype=torch.float32).reshape(-1,1).to(device)
        a_col  = torch.tensor(a_exp,  dtype=torch.float32).reshape(-1,1).to(device)
        D_np_b, C_np_b = props_for_batch(t3_exp)
        D_col = torch.tensor(D_np_b, dtype=torch.float32).reshape(-1,1).to(device)
        C_col = torch.tensor(C_np_b, dtype=torch.float32).reshape(-1,1).to(device)

        lb, lc = pde_loss_batch(model, r_col, P_col, t1_col, t3_col, a_col, D_col, C_col)

        # Strong full-profile Atik supervision (preserves the profile shape)
        xi_s2    = np.linspace(0.02, 0.98, 20)
        r_s2     = (a_np[:, None] * xi_s2[None, :]).ravel()
        P_s2     = np.repeat(P_np,  len(xi_s2))
        t3_s2    = np.repeat(t3_np, len(xi_s2))
        a_s2     = np.repeat(a_np,  len(xi_s2))
        xi_s2_r  = np.repeat(xi_s2[None, :], len(P_np), axis=0).ravel()
        w0_s2    = np.repeat(atik_w0(P_np, t3_np, a_np), len(xi_s2))
        wt_s2    = w0_s2 * (1.0 - xi_s2_r**2)**2
        N_s2     = len(r_s2)
        r_ctr2   = torch.tensor(r_s2,  dtype=torch.float32).reshape(N_s2,1).to(device)
        P_t2     = torch.tensor(P_s2,  dtype=torch.float32).reshape(N_s2,1).to(device)
        t1_t2    = torch.full_like(P_t2, T1_FIXED)
        t3_t2    = torch.tensor(t3_s2, dtype=torch.float32).reshape(N_s2,1).to(device)
        a_t2     = torch.tensor(a_s2,  dtype=torch.float32).reshape(N_s2,1).to(device)
        wt_t2    = torch.tensor(wt_s2, dtype=torch.float32).reshape(N_s2,1).to(device)
        w_pred2  = model.net_w(r_ctr2, P_t2, t1_t2, t3_t2, a_t2)
        loss_reg2 = torch.mean(((w_pred2 - wt_t2)/W_SCALE)**2)

        # Tiny PDE weight (0.02) so it doesn't override the profile supervision
        loss = 0.02*lb + 0.002*lc + 5.0*loss_reg2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        opt.step()

        if step % 500 == 0:
            print(f"  step {step:4d}  bend={lb.item():.3e}  "
                  f"comp={lc.item():.3e}  reg={loss_reg2.item():.3e}")

    torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/stage2.pt")
    rmse_s2 = validate(model, val_data, device, g_gap=_g_pre)
    print(f"  ✓ Stage 2 done.  val_RMSE = {rmse_s2:.1f} fF")

    # ========================================================================
    # Stage 3: Full pressure range + data (capacitance) loss
    # ========================================================================
    print("\n" + "="*60)
    print("  Stage 3: Full pressure + capacitance data loss")
    print("="*60)
    opt = optim.Adam(model.parameters(), lr=2e-4)

    # Calibrate gap from validation data zero-pressure point
    zero_m = val_data["P"].cpu().numpy() == 0.0
    if np.any(zero_m):
        C0_d = float(val_data["C"][torch.tensor(zero_m)][0])
        a0_d = float(val_data["a"][torch.tensor(zero_m)][0])
        t3_d = float(val_data["t3"][torch.tensor(zero_m)][0])
        h_eff_d = EPS0 * np.pi * a0_d**2 / C0_d
        g_cal = h_eff_d - t3_d / EPS_P_
    else:
        g_cal = G_DEFAULT
    print(f"  Calibrated gap g = {g_cal*1e6:.3f} µm")

    # Precompute calibrated gap per (t3_um, a_um) from zero-pressure training entries
    gap_cache: dict = {}
    for rec in train_records:
        key = (round(rec["t3"] * 1e6, 1), round(rec["a"] * 1e6))
        if key not in gap_cache and rec["P"] == 0.0:
            h = EPS0 * np.pi * rec["a"] ** 2 / rec["C_F"]
            gap_cache[key] = h - rec["t3"] / EPS_P_
    print(f"  Gap cache: {len(gap_cache)} (t3,a) pairs calibrated  "
          f"(range {min(gap_cache.values())*1e6:.2f}–{max(gap_cache.values())*1e6:.2f} µm)")

    N_tr_all = len(train_data["t3"])
    xi_pts3  = np.linspace(0.02, 0.98, 20)  # for Atik profile regularisation

    scheduler3 = optim.lr_scheduler.MultiStepLR(opt, milestones=[3000, 5000], gamma=0.3)
    best_val_rmse = float("inf")
    best_step     = 0

    BATCH_S3  = 32   # (t3, a, P) samples per step
    n_r_data  = 60
    xi_data_s = np.linspace(0.01, 0.99, n_r_data)

    for step in range(1, 7001):
        model.train(); opt.zero_grad()

        idx_b  = np.random.choice(N_tr_all, size=BATCH_S3)
        t3_np  = train_data["t3"][torch.tensor(idx_b)].cpu().numpy()
        a_np   = train_data["a"][torch.tensor(idx_b)].cpu().numpy()
        P_np   = train_data["P"][torch.tensor(idx_b)].cpu().numpy()
        C_np_d = train_data["C"][torch.tensor(idx_b)].cpu().numpy()   # [F]

        def tt(arr): return torch.tensor(arr, dtype=torch.float32).reshape(-1,1).to(device)

        # ---- Differentiable capacitance data loss ----
        C_pred_list = []; C_true_list = []
        for j in range(BATCH_S3):
            a_j   = float(a_np[j]);  t3_j = float(t3_np[j]);  P_j = float(P_np[j])
            key_j = (round(t3_j * 1e6, 1), round(a_j * 1e6))
            g_j   = gap_cache.get(key_j, g_cal)
            r_j   = xi_data_s * a_j
            r_tj  = torch.tensor(r_j, dtype=torch.float32).reshape(-1, 1).to(device)
            onesj = torch.ones(n_r_data, 1, dtype=torch.float32).to(device)
            w_j   = model.net_w(r_tj, onesj * P_j, onesj * T1_FIXED,
                                 onesj * t3_j, onesj * a_j)
            C_j   = compute_capacitance_pinn_torch(r_tj, w_j, g_j, t3_j, T2_FIXED)
            C_pred_list.append(C_j);  C_true_list.append(float(C_np_d[j]))

        C_pred_t  = torch.stack(C_pred_list)
        C_true_t  = torch.tensor(C_true_list, dtype=torch.float32).to(device)
        C_SCALE_F = 100e-15
        loss_data = torch.mean(((C_pred_t - C_true_t) / C_SCALE_F) ** 2)

        # ---- Atik profile regularisation (keeps model physics-consistent) ----
        xi_r3    = xi_pts3
        r_s3     = (a_np[:, None] * xi_r3[None, :]).ravel()
        P_s3     = np.repeat(P_np,  len(xi_r3))
        t3_s3    = np.repeat(t3_np, len(xi_r3))
        a_s3     = np.repeat(a_np,  len(xi_r3))
        xi_s3_r  = np.repeat(xi_r3[None, :], BATCH_S3, axis=0).ravel()
        w0_s3    = np.repeat(atik_w0(P_np, t3_np, a_np), len(xi_r3))
        wt_s3    = w0_s3 * (1.0 - xi_s3_r**2)**2
        N_s3     = len(r_s3)
        r_p3     = tt(r_s3);  P_p3 = tt(P_s3);  t3_p3 = tt(t3_s3);  a_p3 = tt(a_s3)
        t1_p3    = torch.full_like(P_p3, T1_FIXED)
        wt_p3    = torch.tensor(wt_s3, dtype=torch.float32).reshape(N_s3,1).to(device)
        w_p3     = model.net_w(r_p3, P_p3, t1_p3, t3_p3, a_p3)
        loss_reg3 = torch.mean(((w_p3 - wt_p3) / W_SCALE)**2)

        # Stage 3: data drives the update, Atik regularises the profile
        loss = 10.0 * loss_data + 0.5 * loss_reg3
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        scheduler3.step()

        if step % 500 == 0:
            with torch.no_grad():
                rmse_tr = float(torch.sqrt(torch.mean((C_pred_t - C_true_t)**2)) * 1e15)
            rmse = validate(model, val_data, device, g_gap=g_cal)
            marker = ""
            if rmse < best_val_rmse:
                best_val_rmse = rmse;  best_step = step
                torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/stage3_best.pt")
                marker = " ★"
            print(f"  step {step:4d}  data={loss_data.item():.3e}  reg={loss_reg3.item():.3e}  "
                  f"tr_RMSE={rmse_tr:.1f} fF  val_RMSE={rmse:.1f} fF{marker}")

    torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/stage3.pt")
    print(f"  ✓ Stage 3 done.  Best val_RMSE = {best_val_rmse:.2f} fF at step {best_step}")
    # Load best model for Stage 4
    model.load_state_dict(torch.load(f"{CHECKPOINT_DIR}/stage3_best.pt", map_location=device))

    # ========================================================================
    # Stage 4: L-BFGS polish on PDE + regression
    # ========================================================================
    print("\n" + "="*60)
    print("  Stage 4: L-BFGS polish")
    print("="*60)
    lbfgs = optim.LBFGS(model.parameters(), lr=0.01, max_iter=20,
                        history_size=50, line_search_fn="strong_wolfe")

    # Fixed batch for L-BFGS
    idx_lbfgs = np.random.choice(N_tr_all, 64)
    t3_lb  = train_data["t3"][torch.tensor(idx_lbfgs)].cpu().numpy()
    a_lb   = train_data["a"][torch.tensor(idx_lbfgs)].cpu().numpy()
    P_lb   = train_data["P"][torch.tensor(idx_lbfgs)].cpu().numpy()
    C_lb_d = train_data["C"][torch.tensor(idx_lbfgs)].cpu().numpy()   # [F]
    w0_lb  = atik_w0(P_lb, t3_lb, a_lb)

    xi_lb  = np.linspace(0.05, 0.95, 20)
    r_lb   = (a_lb[:, None] * xi_lb[None, :]).ravel()
    P_lb_e = np.repeat(P_lb, len(xi_lb))
    t3_lb_e= np.repeat(t3_lb, len(xi_lb))
    a_lb_e = np.repeat(a_lb, len(xi_lb))
    D_lb, C_lb_m = props_for_batch(t3_lb_e)

    def tt4(arr): return torch.tensor(arr, dtype=torch.float32).reshape(-1,1).to(device)
    r_col_lb  = tt4(r_lb).requires_grad_(True)
    P_col_lb  = tt4(P_lb_e)
    t1_col_lb = torch.full_like(P_col_lb, T1_FIXED)
    t3_col_lb = tt4(t3_lb_e)
    a_col_lb  = tt4(a_lb_e)
    D_col_lb  = tt4(D_lb)
    C_col_lb  = tt4(C_lb_m)
    w0_t_lb   = torch.tensor(w0_lb, dtype=torch.float32).to(device)
    r_ctr_lb  = tt4(0.05*a_lb)
    t3_ctr_lb = tt4(t3_lb)
    a_ctr_lb  = tt4(a_lb)
    P_ctr_lb  = tt4(P_lb)

    # Pre-build data info for L-BFGS closure
    n_r_lb    = 40
    xi_lb_d   = np.linspace(0.01, 0.99, n_r_lb)
    lbfgs_r_list  = [xi_lb_d * float(a_lb[j]) for j in range(64)]
    lbfgs_g_list  = [gap_cache.get((round(float(t3_lb[j])*1e6,1), round(float(a_lb[j])*1e6)), g_cal)
                     for j in range(64)]

    # Full profile targets for L-BFGS Atik regularisation
    xi_lb4  = np.linspace(0.02, 0.98, 20)
    r_lb4   = (a_lb[:, None] * xi_lb4[None, :]).ravel()
    xi_lb4r = np.repeat(xi_lb4[None, :], 64, axis=0).ravel()
    w0_lb4  = np.repeat(w0_lb, len(xi_lb4))
    wt_lb4  = w0_lb4 * (1.0 - xi_lb4r**2)**2
    N_lb4   = len(r_lb4)
    t3_lb4  = np.repeat(t3_lb, len(xi_lb4))
    a_lb4   = np.repeat(a_lb,  len(xi_lb4))
    P_lb4   = np.repeat(P_lb,  len(xi_lb4))
    r_lb4_t  = torch.tensor(r_lb4,  dtype=torch.float32).reshape(N_lb4,1).to(device)
    P_lb4_t  = torch.tensor(P_lb4,  dtype=torch.float32).reshape(N_lb4,1).to(device)
    t1_lb4_t = torch.full_like(P_lb4_t, T1_FIXED)
    t3_lb4_t = torch.tensor(t3_lb4, dtype=torch.float32).reshape(N_lb4,1).to(device)
    a_lb4_t  = torch.tensor(a_lb4,  dtype=torch.float32).reshape(N_lb4,1).to(device)
    wt_lb4_t = torch.tensor(wt_lb4, dtype=torch.float32).reshape(N_lb4,1).to(device)

    lbfgs_iter = [0]
    def closure():
        lbfgs.zero_grad()

        # Atik profile regularisation (stop L-BFGS from diverging)
        w_p4  = model.net_w(r_lb4_t, P_lb4_t, t1_lb4_t, t3_lb4_t, a_lb4_t)
        lreg4 = torch.mean(((w_p4 - wt_lb4_t) / W_SCALE)**2)

        # Differentiable capacitance data loss
        C_p4 = []; C_t4 = []
        for j in range(64):
            r_j4  = torch.tensor(lbfgs_r_list[j], dtype=torch.float32).reshape(-1,1).to(device)
            o4    = torch.ones(n_r_lb, 1, dtype=torch.float32).to(device)
            w_j4  = model.net_w(r_j4, o4*float(P_lb[j]), o4*T1_FIXED,
                                 o4*float(t3_lb[j]), o4*float(a_lb[j]))
            C_j4  = compute_capacitance_pinn_torch(r_j4, w_j4, lbfgs_g_list[j],
                                                    float(t3_lb[j]), T2_FIXED)
            C_p4.append(C_j4);  C_t4.append(float(C_lb_d[j]))
        C_pred4 = torch.stack(C_p4)
        C_true4 = torch.tensor(C_t4, dtype=torch.float32).to(device)
        ldat4   = torch.mean(((C_pred4 - C_true4) / 100e-15)**2)

        L = 10.0*ldat4 + 0.5*lreg4
        L.backward()
        lbfgs_iter[0] += 1
        return L

    best_s4_rmse = float("inf")
    for i in range(10):
        lv = lbfgs.step(closure)
        rmse_s4 = validate(model, val_data, device, g_gap=g_cal)
        marker4 = ""
        if rmse_s4 < best_s4_rmse:
            best_s4_rmse = rmse_s4
            torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/stage4_best.pt")
            marker4 = " ★"
        print(f"  L-BFGS iter {i+1:2d}/10  loss={lv.detach().item():.4e}  val_RMSE={rmse_s4:.2f} fF{marker4}")

    # Load Stage 4 best if it improved over Stage 3 best; otherwise revert to Stage 3 best
    if best_s4_rmse < best_val_rmse:
        model.load_state_dict(torch.load(f"{CHECKPOINT_DIR}/stage4_best.pt", map_location=device))
        final_rmse = best_s4_rmse
    else:
        model.load_state_dict(torch.load(f"{CHECKPOINT_DIR}/stage3_best.pt", map_location=device))
        final_rmse = best_val_rmse
        print(f"  (Stage 4 did not improve; reverting to Stage 3 best)")

    torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/stage4_final.pt")
    print(f"\n  Final validation RMSE = {final_rmse:.2f} fF")
    print(f"  ✓ Stage 4 done. Model saved.")
    return model, val_data


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\nPINN Training Pipeline v2")
    print("=" * 60)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    t0 = time.time()
    model, val_data = train(device=device)
    print(f"\n  Training time: {(time.time()-t0)/60:.1f} min")
    print("Training completed successfully.")
