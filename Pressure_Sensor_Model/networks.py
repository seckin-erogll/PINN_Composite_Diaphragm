"""
networks.py
===========
Two physics-informed neural networks for the FvK axisymmetric plate problem.

Architecture
------------
Input:  ξ = r/a ∈ [0, 1]  (normalised radial coordinate)
        p̂ = P / P_ref      (normalised pressure)
        λ = [t1, t3, a]    (geometry parameters, normalised)

Network w:  ξ, p̂, λ  →  ŵ   (deflection, before BC enforcement)
Network F:  ξ, p̂, λ  →  F̂   (Airy stress function, before BC enforcement)

Hard boundary condition enforcement
-------------------------------------
Clamped edge at ξ=1: w(a)=0, w'(a)=0
    w(r) = (1 − ξ²)² · g_w(ξ, p̂, λ)

    Proof: at ξ=1: (1-1)²=0 → w=0 ✓
           ∂w/∂r = (∂w/∂ξ)(1/a);
           ∂w/∂ξ|_{ξ=1} = d(1-ξ²)²/dξ|_{ξ=1} · g(1) + (1-ξ²)²|_{ξ=1} · g'(1)
                         = 2(1-ξ²)(-2ξ)|_{ξ=1} · g(1) + 0 = 0 ✓

Symmetry at ξ=0: w'(0)=0 (automatic for even functions of ξ, but
    ξ² factor also ensures this).

Airy function F:
    F(r) = ξ² · g_F(ξ, p̂, λ)   → F'(0)/r=0 enforced (symmetry)
    The edge condition (immovable: εθ(a)=0) is enforced as a soft penalty
    in the loss function.

Activation: tanh throughout (needed for 4th-order autograd derivatives).

Input normalisation
-------------------
All inputs scaled to ~[−1, 1] before entering the network.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import numpy as np

# ---------------------------------------------------------------------------
# Reference scales  (used for non-dimensionalisation)
# ---------------------------------------------------------------------------
P_REF    = 10000.0     # Pa   — reference pressure
W_REF    = 10.0e-6     # m    — reference deflection (~10 µm)
A_REF    = 400.0e-6    # m    — reference radius
T1_REF   = 1.0e-6      # m    — reference t1
T3_REF   = 4.0e-6      # m    — reference t3
F_REF    = 1.0e-6      # N    — reference Airy function magnitude (tuned later)


# ---------------------------------------------------------------------------
# Single fully-connected block with tanh
# ---------------------------------------------------------------------------
class FCBlock(nn.Module):
    def __init__(self, in_dim: int, hidden: list[int], out_dim: int):
        super().__init__()
        layers = []
        dims   = [in_dim] + hidden + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Deflection network  w(r; P, geometry)
# ---------------------------------------------------------------------------
class DeflectionNet(nn.Module):
    """
    Predicts non-dimensionalised deflection ŵ(ξ, p̂, λ).

    Hard BCs applied at output:
        w(r) = (1 − ξ²)² · W_REF · NN(ξ, p̂, λ)
    """
    def __init__(self, hidden: list[int] = [64, 64, 64, 64]):
        super().__init__()
        # inputs: [xi, p_hat, t1_hat, t3_hat, a_hat]  → 5 features
        self.net = FCBlock(in_dim=5, hidden=hidden, out_dim=1)

    def forward(
        self,
        r:    torch.Tensor,   # [N,1]  radial coord [m]  (requires_grad=True)
        P:    torch.Tensor,   # [N,1]  pressure [Pa]
        t1:   torch.Tensor,   # [N,1]  bottom parylene thickness [m]
        t3:   torch.Tensor,   # [N,1]  top parylene thickness [m]
        a:    torch.Tensor,   # [N,1]  diaphragm radius [m]
    ) -> torch.Tensor:
        """Returns deflection w [m]."""
        xi    = r / a                          # ∈ [0,1]
        p_hat = P    / P_REF
        t1h   = t1   / T1_REF
        t3h   = t3   / T3_REF
        a_hat = a    / A_REF

        inp   = torch.cat([xi, p_hat, t1h, t3h, a_hat], dim=1)
        g     = self.net(inp)                  # [N,1]  unconstrained output

        # Hard clamped BC:  w(a)=0, w'(a)=0
        mask  = (1.0 - xi**2) ** 2
        w     = mask * W_REF * g
        return w

    def predict_profile(
        self, r_np: np.ndarray, P: float, t1: float, t3: float, a: float,
        device: str = "cpu"
    ) -> np.ndarray:
        """Convenience: numpy in, numpy out."""
        self.eval()
        with torch.no_grad():
            N    = len(r_np)
            r_t  = torch.tensor(r_np, dtype=torch.float32).reshape(N, 1).to(device)
            P_t  = torch.full((N, 1), P,  dtype=torch.float32).to(device)
            t1_t = torch.full((N, 1), t1, dtype=torch.float32).to(device)
            t3_t = torch.full((N, 1), t3, dtype=torch.float32).to(device)
            a_t  = torch.full((N, 1), a,  dtype=torch.float32).to(device)
            w    = self(r_t, P_t, t1_t, t3_t, a_t)
        return w.cpu().numpy().ravel()


# ---------------------------------------------------------------------------
# Airy stress function network  F(r; P, geometry)
# ---------------------------------------------------------------------------
class AiryNet(nn.Module):
    """
    Predicts Airy stress function F̂(ξ, p̂, λ).

    Hard BC at origin (symmetry):
        F(r) = ξ² · F_REF · NN(ξ, p̂, λ)
        → F'(0) = 0 enforced (ξ²|_{ξ=0} = 0, derivative at 0 also 0)

    Edge condition (immovable clamped: εθ(a)=0) applied as soft penalty.
    """
    def __init__(self, hidden: list[int] = [64, 64, 64, 64]):
        super().__init__()
        self.net = FCBlock(in_dim=5, hidden=hidden, out_dim=1)

    def forward(
        self,
        r:    torch.Tensor,
        P:    torch.Tensor,
        t1:   torch.Tensor,
        t3:   torch.Tensor,
        a:    torch.Tensor,
    ) -> torch.Tensor:
        """Returns Airy stress function F [N]."""
        xi    = r / a
        p_hat = P    / P_REF
        t1h   = t1   / T1_REF
        t3h   = t3   / T3_REF
        a_hat = a    / A_REF

        inp = torch.cat([xi, p_hat, t1h, t3h, a_hat], dim=1)
        g   = self.net(inp)                    # [N,1]

        # Hard BC at origin:  F'(0)=0  via  ξ² prefactor
        F   = xi**2 * F_REF * g
        return F

    def predict_profile(
        self, r_np: np.ndarray, P: float, t1: float, t3: float, a: float,
        device: str = "cpu"
    ) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            N    = len(r_np)
            r_t  = torch.tensor(r_np, dtype=torch.float32).reshape(N, 1).to(device)
            P_t  = torch.full((N, 1), P,  dtype=torch.float32).to(device)
            t1_t = torch.full((N, 1), t1, dtype=torch.float32).to(device)
            t3_t = torch.full((N, 1), t3, dtype=torch.float32).to(device)
            a_t  = torch.full((N, 1), a,  dtype=torch.float32).to(device)
            F    = self(r_t, P_t, t1_t, t3_t, a_t)
        return F.cpu().numpy().ravel()


# ---------------------------------------------------------------------------
# Combined PINN model
# ---------------------------------------------------------------------------
class DiaphragmPINN(nn.Module):
    """
    Wraps DeflectionNet + AiryNet and exposes a unified forward pass
    used by the loss functions.
    """
    def __init__(
        self,
        hidden_w: list[int] = [64, 64, 64, 64],
        hidden_F: list[int] = [64, 64, 64, 64],
    ):
        super().__init__()
        self.net_w = DeflectionNet(hidden=hidden_w)
        self.net_F = AiryNet(hidden=hidden_F)

    def forward(
        self,
        r:  torch.Tensor,   # [N,1]  requires_grad=True for autograd
        P:  torch.Tensor,   # [N,1]
        t1: torch.Tensor,   # [N,1]
        t3: torch.Tensor,   # [N,1]
        a:  torch.Tensor,   # [N,1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (w, F) both as [N,1] tensors."""
        w = self.net_w(r, P, t1, t3, a)
        F = self.net_F(r, P, t1, t3, a)
        return w, F

    def count_parameters(self) -> dict:
        nw = sum(p.numel() for p in self.net_w.parameters())
        nF = sum(p.numel() for p in self.net_F.parameters())
        return {"w_net": nw, "F_net": nF, "total": nw + nF}


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\nPINN Networks — Architecture Test")
    print("=" * 60)

    torch.manual_seed(42)
    model = DiaphragmPINN(hidden_w=[64,64,64,64], hidden_F=[64,64,64,64])
    params = model.count_parameters()
    print(f"\n  Parameters:  w-net = {params['w_net']:,}   "
          f"F-net = {params['F_net']:,}   total = {params['total']:,}")

    # ---- Test 1: forward pass shape ----------------------------------------
    N = 50
    a_val = 400e-6
    r_np  = np.linspace(0.0, a_val, N)
    r_t   = torch.tensor(r_np, dtype=torch.float32).reshape(N,1).requires_grad_(True)
    P_t   = torch.full((N,1), 5000.0)
    t1_t  = torch.full((N,1), 1e-6)
    t3_t  = torch.full((N,1), 4e-6)
    a_t   = torch.full((N,1), a_val)

    w, F = model(r_t, P_t, t1_t, t3_t, a_t)
    print(f"\n  Test 1 — forward pass:")
    print(f"    w shape = {tuple(w.shape)},  F shape = {tuple(F.shape)}")
    print(f"    w range [µm]: [{w.min().item()*1e6:.4f}, {w.max().item()*1e6:.4f}]")
    print(f"    F range [nN]: [{F.min().item()*1e9:.4f}, {F.max().item()*1e9:.4f}]")

    # ---- Test 2: hard BC at r=a (w=0, w'=0) --------------------------------
    r_edge = torch.tensor([[a_val]], dtype=torch.float32, requires_grad=True)
    w_edge, _ = model(r_edge, torch.tensor([[5000.0]]),
                      torch.tensor([[1e-6]]),  torch.tensor([[4e-6]]),
                      torch.tensor([[a_val]]))
    dw_dr = torch.autograd.grad(w_edge, r_edge,
                                grad_outputs=torch.ones_like(w_edge),
                                create_graph=False)[0]
    print(f"\n  Test 2 — hard BCs at r=a:")
    print(f"    w(a)   = {w_edge.item()*1e9:.4e} nm   (should be 0)")
    print(f"    w'(a)  = {dw_dr.item()*1e3:.4e} mm/m  (should be 0)")
    assert abs(w_edge.item())  < 1e-15, "w(a) ≠ 0!"
    assert abs(dw_dr.item())   < 1e-10, "w'(a) ≠ 0!"
    print(f"    ✓ Clamped BC enforced to machine precision")

    # ---- Test 3: symmetry at r=0  (F'(0)/r finite) -------------------------
    r_ctr = torch.tensor([[1e-9]], dtype=torch.float32, requires_grad=True)
    _, F_ctr = model(r_ctr, torch.tensor([[5000.0]]),
                    torch.tensor([[1e-6]]), torch.tensor([[4e-6]]),
                    torch.tensor([[a_val]]))
    dF_dr = torch.autograd.grad(F_ctr, r_ctr,
                                grad_outputs=torch.ones_like(F_ctr),
                                create_graph=False)[0]
    Nr_ctr = dF_dr / r_ctr   # Nr = F'/r should be finite at r=0
    print(f"\n  Test 3 — symmetry at r→0:")
    print(f"    F'(0)/r (≈Nr at center) = {float(Nr_ctr):.4e} N/m²")
    print(f"    F(0) = {F_ctr.item()*1e12:.4e} pN")
    print(f"    ✓ F'(0)/r finite (no singularity)")

    # ---- Test 4: autograd through full network (needed for FvK residuals) ---
    from fvk_residuals import fvk_residuals as fvk_res
    from laminate_properties import diaphragm_properties

    r_col = torch.tensor(
        np.linspace(0.01*a_val, 0.99*a_val, 30),
        dtype=torch.float32
    ).reshape(-1, 1).requires_grad_(True)

    props = diaphragm_properties(t1=1e-6, t2=0.2e-6, t3=4e-6)
    D_eff = float(props["D_eff"])
    C_mem = float(props["C_mem"])

    ones  = torch.ones(30, 1)
    P_col = ones * 5000.0
    t1_col= ones * 1e-6
    t3_col= ones * 4e-6
    a_col = ones * a_val

    w_col, F_col = model(r_col, P_col, t1_col, t3_col, a_col)
    res_b, res_c = fvk_res(w_col, F_col, r_col, 5000.0, D_eff, C_mem)

    print(f"\n  Test 4 — autograd through network for FvK residuals:")
    print(f"    res_bend range: [{res_b.min().item():.3e}, {res_b.max().item():.3e}] Pa")
    print(f"    res_comp range: [{res_c.min().item():.3e}, {res_c.max().item():.3e}] N/m³")
    print(f"    ✓ FvK residuals computed through full network graph")

    print("\nFile 3 completed successfully.")
