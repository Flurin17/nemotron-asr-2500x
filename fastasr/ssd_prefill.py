"""Fully fused Mamba-2 (SSD) prefill for short sequences, one Triton launch, NVIDIA GPUs with tensor cores (tuned on SM120).

One program owns (sequence, head, HB rows of headdim) and walks the sequence in tiles of T tokens, keeping the SSM state in
registers. Per tile, with a = dt*A, s = cumsum(a) inside the tile and S = state before the tile:
    y_m  = e^{s_m} C_m S^T + sum_{k<=m} (C_m B_k^T) e^{s_m-s_k} dt_k x_k + D x_m
    S    = e^{s_last} S + sum_k x_k^T (e^{s_last-s_k} dt_k B_k)
The stock path materialises S for every 128-token chunk (heads*headdim*dstate = 2 MB in FP32) and moves it through DRAM
several times; here only the initial state is read and the final state is written, both straight from/to the cache slot.
Slot 0 is vLLM's null block and is never assigned to a real sequence."""
import torch, triton, triton.language as tl

@triton.jit
def fexp(x):   # exp2 is a hardware instruction
    return tl.exp2(x * 1.4426950408889634)

@triton.jit
def _ssd_fused(x_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, D_ptr, bias_ptr, cu_ptr, out_ptr, state_ptr, slot_ptr, has_ptr,
               sx_l: tl.int64, sx_h: tl.int64, sx_d: tl.int64, sdt_l: tl.int64, sdt_h: tl.int64,
               sb_l: tl.int64, sb_g: tl.int64, sc_l: tl.int64, sc_g: tl.int64, so_l: tl.int64, so_h: tl.int64,
               ss_b: tl.int64, ss_h: tl.int64, ss_d: tl.int64,
               ratio: tl.constexpr, DSTATE: tl.constexpr, T: tl.constexpr, HB: tl.constexpr, HAS_INIT: tl.constexpr):
    b_id = tl.program_id(2); h = tl.program_id(1).to(tl.int64); hb = tl.program_id(0)
    start = tl.load(cu_ptr + b_id).to(tl.int64); L = (tl.load(cu_ptr + b_id + 1).to(tl.int64) - start).to(tl.int32)
    g = h // ratio
    ot = tl.arange(0, T); od = hb * HB + tl.arange(0, HB); on = tl.arange(0, DSTATE)
    A = tl.load(A_ptr + h).to(tl.float32); D = tl.load(D_ptr + h).to(tl.float32); bias = tl.load(bias_ptr + h).to(tl.float32)
    slot = tl.load(slot_ptr + b_id).to(tl.int64)
    s_ptrs = state_ptr + slot * ss_b + h * ss_h + od[:, None] * ss_d + on[None, :]
    if HAS_INIT:
        has = tl.load(has_ptr + b_id) != 0
        S = tl.load(s_ptrs, mask=has, other=0.0).to(tl.float32)
    else:
        S = tl.zeros((HB, DSTATE), dtype=tl.float32)
    x_ptrs = x_ptr + start * sx_l + h * sx_h + ot[:, None] * sx_l + od[None, :] * sx_d
    o_ptrs = out_ptr + start * so_l + h * so_h + ot[:, None] * so_l + od[None, :]
    B_ptrs = B_ptr + start * sb_l + g * sb_g + ot[:, None] * sb_l + on[None, :]
    C_ptrs = C_ptr + start * sc_l + g * sc_g + ot[:, None] * sc_l + on[None, :]
    d_ptrs = dt_ptr + start * sdt_l + h * sdt_h + ot * sdt_l
    causal = ot[:, None] >= ot[None, :]
    for t in range(0, L, T):
        m = ot < L - t; m2 = m[:, None]
        dt = tl.load(d_ptrs, mask=m, other=0.0).to(tl.float32) + bias
        dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)
        dt = tl.where(m, dt, 0.0)
        s = tl.cumsum(dt * A, axis=0)
        last = tl.sum(dt * A, axis=0)
        x = tl.load(x_ptrs, mask=m2, other=0.0).to(tl.bfloat16)
        B = tl.load(B_ptrs, mask=m2, other=0.0).to(tl.bfloat16)
        C = tl.load(C_ptrs, mask=m2, other=0.0).to(tl.bfloat16)
        y = tl.dot(C, tl.trans(S.to(tl.bfloat16))) * fexp(s)[:, None]
        cb = tl.dot(C, tl.trans(B))
        cb = tl.where(causal, cb * fexp(tl.minimum(s[:, None] - s[None, :], 0.0)) * dt[None, :], 0.0)
        y = tl.dot(cb.to(tl.bfloat16), x, acc=y)
        y += x.to(tl.float32) * D
        tl.store(o_ptrs, y.to(out_ptr.dtype.element_ty), mask=m2)
        w = fexp(tl.minimum(last - s, 0.0)) * dt
        S = tl.dot(tl.trans(x), (B.to(tl.float32) * w[:, None]).to(tl.bfloat16), acc=S * fexp(last))
        x_ptrs += T * sx_l; o_ptrs += T * so_l; B_ptrs += T * sb_l; C_ptrs += T * sc_l; d_ptrs += T * sdt_l
    tl.store(s_ptrs, S.to(state_ptr.dtype.element_ty))

CFG = dict(T=32, num_warps=4, num_stages=1)
def ssd_conv_fused(r, dt, A, D, dt_bias, cu, out, state, slots, has, w, wb, conv_state, HEADS, GROUPS, HD, N, **over):
    """r (L, heads*HD+2*groups*N) raw projection; w (dim,4), wb (dim) conv weights; conv_state (slots,dim,3)."""
    c = {**CCFG, **over}; n = cu.shape[0] - 1; ca = slots
    assert r.stride(1) == 1 and w.stride(1) == 1 and w.shape[1] == 4 and wb.stride(0) == 1 and out.stride(-1) == 1 and state.stride(-1) == 1 and D.dim() == 1 and slots.stride(0) == 1
    _ssd_conv_fused[(HEADS, n)](r, dt, A, D, dt_bias, cu, out, state, slots, has, w, wb, conv_state, r.stride(0), dt.stride(0), dt.stride(1), out.stride(0), out.stride(1),
        state.stride(0), state.stride(1), state.stride(2), conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), w.stride(0),
        HEADS=HEADS, GROUPS=GROUPS, HD=HD, DSTATE=N, T=c['T'], HAS_INIT=has is not None, num_warps=c['num_warps'], num_stages=c['num_stages'])
    _conv_state[(triton.cdiv(r.shape[1], 512), n)](r, cu, slots, has, conv_state, r.stride(0), conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), DIM=r.shape[1], W=512, HAS_INIT=has is not None, num_warps=4)

CFG = dict(T=32, HB=64, num_warps=4, num_stages=2)

def ssd_fused(x, dt, A, B, C, D, dt_bias, cu, out, state, slots, has, **over):
    """x,out (L,heads,headdim) dt (L,heads) B,C (L,groups,dstate) cu (n+1) state (slots,heads,headdim,dstate) slots (n)
    has (n) bool or None: which sequences continue from the state in their slot. Writes out and the final states."""
    c = {**CFG, **over}; L, H, hd = x.shape; G, N = B.shape[1:]; n = cu.shape[0] - 1
    if B.stride(-1) != 1: B = B.contiguous()
    if C.stride(-1) != 1: C = C.contiguous()
    assert out.stride(-1) == 1 and state.stride(-1) == 1 and A.stride(0) == D.stride(0) == dt_bias.stride(0) == slots.stride(0) == 1 and D.dim() == 1
    _ssd_fused[(hd // c['HB'], H, n)](
        x, dt, A, B, C, D, dt_bias, cu, out, state, slots, has, x.stride(0), x.stride(1), x.stride(2), dt.stride(0), dt.stride(1),
        B.stride(0), B.stride(1), C.stride(0), C.stride(1), out.stride(0), out.stride(1),
        state.stride(0), state.stride(1), state.stride(2), ratio=H // G, DSTATE=N, T=c['T'], HB=c['HB'],
        HAS_INIT=has is not None, num_warps=c['num_warps'], num_stages=c['num_stages'], **({'maxnreg': c['maxnreg']} if c.get('maxnreg') else {}))
