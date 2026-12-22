"""Paged causal attention for strongly grouped GQA (here 32 query heads on 2 KV heads) with few query tokens per sequence.
FlashAttention-2 runs one program per (sequence, query head) with a 128-row tile that holds only 1-8 real query rows. All query
heads of a group read the same K/V, so here one program stacks HP heads x QB query positions into one tile: ~16x fewer
programs and K/V reads. Same maths: exact softmax, BF16 inputs, FP32 accumulation."""
import torch, triton, triton.language as tl

@triton.jit
def _gqa(q_ptr, k_ptr, v_ptr, o_ptr, cu_ptr, len_ptr, bt_ptr, scale,
         sq_t: tl.int64, sq_h: tl.int64, so_t: tl.int64, so_h: tl.int64, sk_b: tl.int64, sk_t: tl.int64, sk_h: tl.int64, sbt: tl.int64,
         GROUP: tl.constexpr, HP: tl.constexpr, QB: tl.constexpr, N: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
    part = tl.program_id(0); kh = part // (GROUP // HP); sub = part % (GROUP // HP)
    b = tl.program_id(1); c = tl.program_id(2)
    start = tl.load(cu_ptr + b); nq = tl.load(cu_ptr + b + 1) - start
    if c * QB >= nq: return
    L = tl.load(len_ptr + b)
    r = tl.arange(0, HP * QB); h = (kh * GROUP + sub * HP + r // QB).to(tl.int64); qi = c * QB + r % QB
    od = tl.arange(0, D); on = tl.arange(0, N)
    qm = (qi < nq)[:, None]; tok = (start + qi).to(tl.int64)
    q = tl.load(q_ptr + (tok * sq_t + h * sq_h)[:, None] + od[None, :], mask=qm, other=0.0)
    pos = L - nq + qi                                     # absolute position of each query row
    end = tl.minimum(L, L - nq + (c + 1) * QB)            # last key any row may see
    acc = tl.zeros((HP * QB, D), dtype=tl.float32); l = tl.zeros((HP * QB,), dtype=tl.float32); m = tl.full((HP * QB,), -float('inf'), dtype=tl.float32)
    bt = bt_ptr + b * sbt
    for n0 in range(0, end, N):
        kp = n0 + on; km = kp < end
        blk = tl.load(bt + kp // BS, mask=km, other=0).to(tl.int64)
        off = (blk * sk_b + (kp % BS).to(tl.int64) * sk_t + kh.to(tl.int64) * sk_h)[:, None] + od[None, :]
        k = tl.load(k_ptr + off, mask=km[:, None], other=0.0)
        v = tl.load(v_ptr + off, mask=km[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(kp[None, :] <= pos[:, None], s, -float('inf'))
        mn = tl.maximum(m, tl.max(s, 1))
        p = tl.exp2(s - mn[:, None]); a = tl.exp2(m - mn)
        l = l * a + tl.sum(p, 1); m = mn
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc * a[:, None])
    acc = acc / tl.maximum(l, 1e-30)[:, None]
    tl.store(o_ptr + (tok * so_t + h * so_h)[:, None] + od[None, :], acc.to(o_ptr.dtype.element_ty), mask=qm)

CFG = dict(HP=16, QB=8, N=64, num_warps=8, num_stages=1)
def gqa(q, k, v, out, cu, lens, bt, max_q, scale, **over):
    """q,out (tokens,heads,D); k,v (blocks,block_size,kv_heads,D) paged; cu (n+1); lens (n) total length; bt (n,max_blocks)."""
    c = {**CFG, **over}; H, D = q.shape[1:]; BS, KH = k.shape[1:3]; G = H // KH
    assert k.stride() == v.stride() and q.stride(-1) == k.stride(-1) == out.stride(-1) == 1
    _gqa[(KH * (G // c['HP']), cu.shape[0] - 1, triton.cdiv(int(max_q), c['QB']))](
        q, k, v, out, cu, lens, bt, scale * 1.4426950408889634, q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k.stride(0), k.stride(1), k.stride(2), bt.stride(0), GROUP=G, HP=c['HP'], QB=c['QB'], N=c['N'], D=D, BS=BS,
        num_warps=c['num_warps'], num_stages=c['num_stages'])
