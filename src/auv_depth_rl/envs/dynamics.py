from __future__ import annotations

import torch

from .utils import (
    IDX_DEPTH,
    IDX_P,
    IDX_PITCH,
    IDX_Q,
    IDX_R,
    IDX_ROLL,
    IDX_U,
    IDX_V,
    IDX_W,
    IDX_X,
    IDX_Y,
    IDX_YAW,
    wrap_angle,
)


M = 8.25
W = 81.0
B = 81.0
Z_G = 0.003
I_XX = 0.0164
I_YY = 0.50789 * 2.0
I_ZZ = 0.50789 * 2.0

X_DOTU = -0.8362
Y_DOTV = -13.722
Y_DOTR = -0.7118
Z_DOTW = -13.142
Z_DOTQ = 0.2693
K_DOTP = -1.162
M_DOTW = -0.1343
M_DOTQ = -0.804
N_DOTV = 0.2096
N_DOTR = -0.7511

X_UU = -2.0558
Y_V = -26.088
Y_R = 21.677
Z_W = -25.189
Z_Q = -20.746
K_P = 0.0
M_W = 3.2826
M_Q = -4.325
N_V = -2.0113
N_R = -4.1603

X_WQ = 0.0
X_QQ = 0.0
X_VR = 0.0
X_RR = 0.0
Y_VV = 0.0
Y_RR = 0.0
Y_UR = 0.0
Y_WP = 0.0
Y_PQ = 0.0
Z_WW = 0.0
Z_QQ = 0.0
Z_UQ = 0.0
Z_VP = 0.0
Z_RP = 0.0
M_WW = 0.0
M_QQ = 0.0
M_UQ = 0.0
M_UW = 0.0
M_VP = 0.0
M_RP = 0.0
N_VV = 0.0
N_RR = 0.0
N_UV = 0.0
N_UR = 0.0
N_WP = 0.0
N_PQ = 0.0

Y_UUDR = -7.6 * 0.9
Z_UUDS = -7.6
M_UUDS = -2.7
N_UUDR = 2.7 * 0.9


def _mass_matrix(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(
        [
            [M - X_DOTU, 0.0, 0.0, 0.0, M * Z_G, 0.0],
            [0.0, M - Y_DOTV, 0.0, -M * Z_G, 0.0, -Y_DOTR],
            [0.0, 0.0, M - Z_DOTW, 0.0, -Z_DOTQ, 0.0],
            [0.0, -M * Z_G, 0.0, I_XX - K_DOTP, 0.0, 0.0],
            [M * Z_G, 0.0, -M_DOTW, 0.0, I_YY - M_DOTQ, 0.0],
            [0.0, -N_DOTV, 0.0, 0.0, 0.0, I_ZZ - N_DOTR],
        ],
        device=device,
        dtype=dtype,
    )


def _reshape_control(
    control: torch.Tensor | float,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    tensor = torch.as_tensor(control, device=device, dtype=dtype).reshape(-1)
    if tensor.numel() == 1:
        return tensor.expand(batch)
    if tensor.numel() != batch:
        raise ValueError(f"{name} must broadcast to batch size {batch}, got {tensor.numel()}")
    return tensor


def armsauv_dynamic_six_dof_torch(
    state: torch.Tensor,
    prop: torch.Tensor,
    stern: torch.Tensor,
    rudder: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    squeeze = False
    if state.ndim == 1:
        state = state.unsqueeze(0)
        squeeze = True
    if state.ndim != 2 or state.shape[1] != 12:
        raise ValueError("state must have shape [batch, 12]")

    device = state.device
    dtype = state.dtype
    batch = state.shape[0]

    prop = _reshape_control(prop, batch, device, dtype, "prop")
    stern = _reshape_control(stern, batch, device, dtype, "stern")
    rudder = _reshape_control(rudder, batch, device, dtype, "rudder")

    x = state[:, IDX_X]
    y = state[:, IDX_Y]
    z = state[:, IDX_DEPTH]
    phi = state[:, IDX_ROLL]
    theta = state[:, IDX_PITCH]
    psi = state[:, IDX_YAW]
    u = state[:, IDX_U]
    v = state[:, IDX_V]
    w = state[:, IDX_W]
    p = state[:, IDX_P]
    q = state[:, IDX_Q]
    r = state[:, IDX_R]

    f = torch.stack(
        (
            -M * v * r + M * w * q + M * Z_G * p * r,
            -M * w * p + M * u * r + M * Z_G * q * r,
            -M * u * q + M * v * p - M * Z_G * (p * p + q * q),
            (I_ZZ - I_YY) * q * r + M * Z_G * (w * p - u * r),
            (I_XX - I_ZZ) * r * p - M * Z_G * (v * r - w * p),
            (I_YY - I_XX) * p * q,
        ),
        dim=1,
    )

    hs = torch.stack(
        (
            -(W - B) * torch.sin(theta),
            (W - B) * torch.cos(theta) * torch.sin(phi),
            (W - B) * torch.cos(theta) * torch.cos(phi),
            -Z_G * W * torch.cos(theta) * torch.sin(phi),
            -Z_G * W * torch.sin(theta),
            torch.zeros_like(theta),
        ),
        dim=1,
    )

    hy = torch.stack(
        (
            X_UU * u * u + X_WQ * w * q + X_QQ * q * q + X_VR * v * r + X_RR * r * r,
            Y_V * v + Y_VV * v * torch.abs(v) + Y_R * r + Y_RR * r * torch.abs(r) + Y_UR * u * r + Y_WP * w * p + Y_PQ * p * q,
            Z_W * w + Z_WW * w * torch.abs(w) + Z_Q * q + Z_QQ * q * torch.abs(q) + Z_UQ * u * q + Z_VP * v * p + Z_RP * r * p,
            K_P * p,
            M_W * w + M_WW * w * torch.abs(w) + M_Q * q + M_QQ * q * torch.abs(q) + M_UQ * u * q + M_UW * u * w + M_VP * v * p + M_RP * r * p,
            N_V * v + N_VV * v * torch.abs(v) + N_R * r + N_RR * r * torch.abs(r) + N_UV * u * v + N_UR * u * r + N_WP * w * p + N_PQ * p * q,
        ),
        dim=1,
    )

    hc = torch.stack(
        (
            prop,
            Y_UUDR * u * u * rudder,
            Z_UUDS * u * u * stern,
            torch.zeros_like(prop),
            M_UUDS * u * u * stern,
            N_UUDR * u * u * rudder,
        ),
        dim=1,
    )

    mass_matrix = _mass_matrix(device, dtype).expand(batch, -1, -1)
    rhs = (-f + hy + hs + hc).unsqueeze(-1)
    acc = torch.linalg.solve(mass_matrix, rhs).squeeze(-1)

    dot_x = u * torch.cos(psi) * torch.cos(theta) - v * torch.sin(psi) + w * torch.cos(psi) * torch.sin(theta)
    dot_y = u * torch.sin(psi) * torch.cos(theta) + v * torch.cos(psi) + w * torch.sin(psi) * torch.sin(theta)
    dot_z = -u * torch.sin(theta) + w * torch.cos(theta)
    dot_theta = q
    dot_psi = r

    next_state = state.clone()
    next_state[:, IDX_X] = x + dot_x * dt
    next_state[:, IDX_Y] = y + dot_y * dt
    next_state[:, IDX_DEPTH] = torch.clamp_min(z + dot_z * dt, 0.0)
    next_state[:, IDX_ROLL] = 0.0
    next_state[:, IDX_PITCH] = wrap_angle(theta + dot_theta * dt)
    next_state[:, IDX_YAW] = wrap_angle(psi + dot_psi * dt)
    next_state[:, IDX_U] = u + acc[:, 0] * dt
    next_state[:, IDX_V] = v + acc[:, 1] * dt
    next_state[:, IDX_W] = w + acc[:, 2] * dt
    next_state[:, IDX_P] = 0.0
    next_state[:, IDX_Q] = q + acc[:, 4] * dt
    next_state[:, IDX_R] = r + acc[:, 5] * dt
    if squeeze:
        return next_state[0]
    return next_state


def armsauv_dynamic_six_dof(
    state: torch.Tensor,
    prop: torch.Tensor,
    stern: torch.Tensor,
    rudder: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    return armsauv_dynamic_six_dof_torch(state, prop=prop, stern=stern, rudder=rudder, dt=dt)


__all__ = [
    "armsauv_dynamic_six_dof",
    "armsauv_dynamic_six_dof_torch",
]
