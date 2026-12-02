"""Stabilized LayerRoPE gains for the fp8 weight refresh (PR #385, shikhar-srivastava).

Computes all (site, layer) per-channel gain rows in one Triton launch, with smooth tanh gate
bounding (1.2 * tanh(arg / 1.2)) so exponential gates cannot diverge on any seed while staying
linear (slope 1.0) at init.
"""
import torch
import triton
import triton.language as tl

LAYER_ROPE_GATE_CAP = 1.2


@triton.jit
def _layer_rope_gain_rows_kernel(gates_ptr, gammas_ptr, freqs_ptr, sites_ptr, layers_ptr, out_ptr,
                                 D: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr, CAP: tl.constexpr):
    row = tl.program_id(0)
    site = tl.load(sites_ptr + row)
    u = tl.log(tl.load(layers_ptr + row).to(tl.float32) + 1.0)
    alpha = tl.load(gates_ptr + site * 4 + 0)
    beta = tl.load(gates_ptr + site * 4 + 1)
    alpha_rot = tl.load(gates_ptr + site * 4 + 2)
    beta_rot = tl.load(gates_ptr + site * 4 + 3)
    # Smooth tanh cap: linear with slope 1 near 0, strictly bounded in [exp(-CAP), exp(CAP)].
    arg_m = (alpha + beta * u) / CAP
    arg_r = (alpha_rot + beta_rot * u) / CAP
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1) using libdevice/math-free safe formula
    em2 = tl.exp(-2.0 * tl.abs(arg_m))
    tm = tl.where(arg_m >= 0.0, (1.0 - em2) / (1.0 + em2), -(1.0 - em2) / (1.0 + em2))
    er2 = tl.exp(-2.0 * tl.abs(arg_r))
    tr = tl.where(arg_r >= 0.0, (1.0 - er2) / (1.0 + er2), -(1.0 - er2) / (1.0 + er2))
    mag = tl.exp(CAP * tm)
    rot = tl.exp(CAP * tr)
    j = tl.arange(0, BLOCK)
    mask = j < HALF
    theta = rot * tl.load(freqs_ptr + j, mask=mask, other=0.0)
    c = tl.cos(theta)
    s = tl.sin(theta)
    gu = tl.load(gammas_ptr + site * D + 2 * j, mask=mask, other=0.0)
    gv = tl.load(gammas_ptr + site * D + 2 * j + 1, mask=mask, other=0.0)
    tl.store(out_ptr + row * D + 2 * j, (mag * (gu * c - gv * s)).to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + row * D + 2 * j + 1, (mag * (gu * s + gv * c)).to(tl.bfloat16), mask=mask)


def layer_rope_gain_rows(gates: torch.Tensor, gammas: torch.Tensor, freqs: torch.Tensor,
                         sites: torch.Tensor, layers: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """out[r] = the bf16 gain of site sites[r] at layer layers[r]; gates (4, 4) and gammas (4, D) fp32."""
    rows, D = out.shape
    assert gates.shape == (4, 4) and gammas.shape == (4, D) and gates.dtype == gammas.dtype == torch.float32
    assert gates.is_contiguous() and gammas.is_contiguous() and out.is_contiguous()
    assert sites.shape == layers.shape == (rows,)
    _layer_rope_gain_rows_kernel[(rows,)](gates, gammas, freqs, sites, layers, out,
                                          D=D, HALF=D // 2, BLOCK=triton.next_power_of_2(D // 2),
                                          CAP=LAYER_ROPE_GATE_CAP, num_warps=4)
    return out
