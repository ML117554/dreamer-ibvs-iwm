"""Validate the analytical action Jacobian of the incremental RSSM.

The pathwise actor gradient differentiates through ``RSSM.img_step_aug``:

    xi_t     = [z_t, h_t, dz_t, a_{t-1}]
    xi_{t+1} = F_phi(xi_t, a_t)

The one-step Jacobian d xi_{t+1} / d a_t is, from the chain rule,

    d z_{t+1}/d a_t = B
        + (dA/dh_{t+1} dz_t + dB/dh_{t+1} (a_t - a_{t-1})) G_a
    d h_{t+1}/d a_t = G_a
    d dz_{t+1}/d a_t = d z_{t+1}/d a_t
    d a_t/d a_t = I

where G_a = d h_{t+1} / d a_t.  This script checks that:

  1. autograd through ``img_step_aug`` matches central finite differences;
  2. autograd matches the explicit structural formula above.

Usage:
    python scripts/check_iwm_action_jacobian.py [--device cpu|cuda:0]
"""

import argparse
import sys
import types
from pathlib import Path

import torch
from torch.func import jacrev, vmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rssm import RSSM  # noqa: E402


def build_rssm(device):
    config = types.SimpleNamespace(
        stoch=4,
        deter=16,
        hidden=16,
        act="SiLU",
        device=device,
        obs_layers=1,
        dyn_layers=1,
        blocks=4,
        min_std=0.1,
        max_std=1.0,
        z_clip=10.0,
        iwm_delta_clip=10.0,
        iwm_hidden=32,
    )
    rssm = RSSM(config, embed_size=4, act_dim=3).to(device)
    rssm.eval()
    return rssm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    # Double precision makes the finite-difference reference accurate enough
    # to expose implementation errors at the ~1e-6 level.
    rssm = build_rssm(device).double()
    dtype = torch.float64

    S, D, A = rssm.flat_stoch, rssm._deter, rssm._act_dim
    z = torch.randn(args.batch, S, device=device, dtype=dtype) * 0.05
    h = torch.randn(args.batch, D, device=device, dtype=dtype) * 0.05
    dz = torch.randn(args.batch, S, device=device, dtype=dtype) * 0.01
    a_prev = torch.rand(args.batch, A, device=device, dtype=dtype) * 0.2 - 0.1
    action = torch.rand(args.batch, A, device=device, dtype=dtype) * 0.2 - 0.1

    def aug_step(z_, h_, dz_, ap_, a_):
        zn, hn, dzn = rssm.img_step_aug(z_, h_, dz_, ap_, a_)
        # xi_{t+1} = [z_{t+1}, h_{t+1}, dz_{t+1}, a_t]
        return torch.cat([zn, hn, dzn, a_], dim=-1)

    def aug_step_single(z_, h_, dz_, ap_, a_):
        # vmap removes the batch dimension; add a singleton batch for the
        # block-GRU implementation (which reads the batch size from ``action``).
        return aug_step(
            z_.unsqueeze(0), h_.unsqueeze(0), dz_.unsqueeze(0),
            ap_.unsqueeze(0), a_.unsqueeze(0),
        ).squeeze(0)

    # --- Autograd Jacobian: (N, F, A) ---
    jac = vmap(jacrev(aug_step_single, argnums=4))(z, h, dz, a_prev, action)

    # --- Central finite differences ---
    eps = 1e-5
    jac_fd = []
    for j in range(A):
        e = torch.zeros_like(action)
        e[:, j] = eps
        f_plus = aug_step(z, h, dz, a_prev, action + e)
        f_minus = aug_step(z, h, dz, a_prev, action - e)
        jac_fd.append((f_plus - f_minus) / (2 * eps))
    jac_fd = torch.stack(jac_fd, dim=-1)

    err_fd = (jac - jac_fd).abs().max().item()
    rel = (jac - jac_fd).abs().max().item() / jac_fd.abs().max().clamp_min(1e-8).item()
    print(f"[autograd vs finite differences] max abs err = {err_fd:.3e}  rel = {rel:.3e}")

    # --- Explicit structural formula (Eq. 1/3) ---
    # Work on a singleton batch; this path is only used for validation.
    z0, h0, dz0, ap0, a0 = z[0:1], h[0:1], dz[0:1], a_prev[0:1], action[0:1]
    z_prev = z0 - dz0
    h_next = rssm._deter_net(z0, h0, a0)
    A_mat, B_mat = rssm._iwm(h_next, z_prev, ap0)
    A_mat, B_mat = A_mat[0], B_mat[0]
    delta_a = (a0 - ap0)[0]

    # G_a = dh_{t+1}/da_t  (D, A)
    G_a = jacrev(lambda aa: rssm._deter_net(z0, h0, aa))(a0).reshape(D, A)

    # dA/dh and dB/dh evaluated at h_{t+1}.
    dA_dh = jacrev(lambda hh: rssm._iwm(hh, z_prev, ap0)[0].reshape(-1))(h_next)
    dB_dh = jacrev(lambda hh: rssm._iwm(hh, z_prev, ap0)[1].reshape(-1))(h_next)
    dA_dh = dA_dh.reshape(S, S, D)
    dB_dh = dB_dh.reshape(S, A, D)

    # (dA/dh . dz) (S, D) and (dB/dh . da) (S, D)
    context_A = torch.einsum("isd,s->id", dA_dh, dz0[0])
    context_B = torch.einsum("imd,m->id", dB_dh, delta_a)
    jac_explicit_z = B_mat + (context_A + context_B) @ G_a

    # Full augmented Jacobian.
    jac_explicit = torch.zeros(S + D + S + A, A, device=device, dtype=dtype)
    jac_explicit[:S] = jac_explicit_z
    jac_explicit[S : S + D] = G_a
    jac_explicit[S + D : S + D + S] = jac_explicit_z
    jac_explicit[S + D + S :] = torch.eye(A, device=device, dtype=dtype)

    err_explicit = (jac[0] - jac_explicit).abs().max().item()
    print(f"[autograd vs explicit formula]   max abs err = {err_explicit:.3e}")
    print(f"  |B| = {B_mat.abs().max().item():.3e}, "
          f"|context| = {((context_A + context_B) @ G_a).abs().max().item():.3e}")

    print("  explicit direct+context decomposition matches autograd"
          if err_explicit < 1e-5 else "  MISMATCH")

    ok = err_fd < 1e-4 and err_explicit < 1e-5
    print("JACOBIAN CHECK PASSED" if ok else "JACOBIAN CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
