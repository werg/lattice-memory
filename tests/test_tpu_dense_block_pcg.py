"""Verify exact forward + implicit-backward parity of the TPU dense-block MXU PCG solver."""

from __future__ import annotations

import pytest
import torch

import lattice_memory.core as lmc


@pytest.mark.parametrize("m_dim,rel_tol", [(64, 1e-4), (256, 2.5e-2)])
def test_dense_block_tpu_pcg_forward_and_backward_parity(
    monkeypatch: pytest.MonkeyPatch, m_dim: int, rel_tol: float
) -> None:
    torch.manual_seed(42)
    b_solve, n_h, n_sup, blk_nodes, s_cols = 2, 3, 16, 32, 8
    num_blocks = b_solve * n_h
    num_nodes = num_blocks * blk_nodes
    n_rows = num_blocks * n_sup
    bh_off = torch.arange(num_blocks).view(num_blocks, 1, 1) * blk_nodes
    indices = (torch.randint(0, blk_nodes, (num_blocks, n_sup, s_cols)) + bh_off).reshape(
        n_rows, s_cols
    )

    w0 = torch.softmax(torch.randn(n_rows, s_cols), dim=-1)
    v0 = torch.randn(b_solve * n_sup, m_dim)
    a0 = torch.full((num_nodes,), 0.05)
    om0 = (torch.rand(n_rows) > 0.2).float()
    grad_out = torch.randn(num_nodes, m_dim)

    orig = lmc._can_use_tpu_dense_block

    def _run(force_dense: bool) -> tuple[torch.Tensor, ...]:
        if force_dense:
            monkeypatch.setattr(
                lmc,
                "_can_use_tpu_dense_block",
                lambda *args, **kw: orig(*args, force=True, **kw),
            )
        else:
            monkeypatch.setattr(lmc, "_can_use_tpu_dense_block", lambda *args, **kw: False)
        w = w0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        a = a0.clone().requires_grad_(True)
        om = om0.clone().requires_grad_(True)
        out = lmc.LatticePCGImplicitSolve.apply(
            indices, w, v, a, om, num_nodes, 40, 0.0, num_blocks, n_h
        )
        assert isinstance(out, torch.Tensor)
        (out * grad_out).sum().backward()
        assert w.grad is not None and v.grad is not None and a.grad is not None and om.grad is not None
        return out.detach(), w.grad.detach(), v.grad.detach(), a.grad.detach(), om.grad.detach()

    ref = _run(False)
    den = _run(True)
    for name, r, d in zip(("m_star", "grad_w", "grad_v", "grad_a", "grad_om"), ref, den, strict=True):
        err = float((r - d).abs().max().item())
        rel = err / (float(r.abs().max().item()) + 1e-12)
        assert rel < rel_tol, f"{name} mismatch for m_dim={m_dim}: max_abs={err:.3e}, rel={rel:.3e}"
