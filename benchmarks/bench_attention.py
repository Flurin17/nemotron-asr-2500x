import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import random, time, torch
from fastasr import gqa_attention as Q
from vllm.v1.attention.backends.flash_attn import flash_attn_varlen_func as fa
torch.manual_seed(0); random.seed(0); dev = 'cuda'
BS, KH, H, D = 16, 2, 32, 128
def bench(f, n=40):
    for _ in range(3): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1e3
def case(name, nqs, ctx, cfgs):
    n = len(nqs); lens = [c + q for c, q in zip(ctx, nqs)]; mb = max((L + BS - 1) // BS for L in lens); nb = sum((L + BS - 1) // BS for L in lens) + 1
    perm = torch.randperm(nb - 1) + 1; bt = torch.zeros(n, mb, dtype=torch.int32); i = 0
    for s, L in enumerate(lens):
        w = (L + BS - 1) // BS; bt[s, :w] = perm[i:i + w]; i += w
    kv = torch.randn(nb, KH, BS, 2 * D, device=dev, dtype=torch.bfloat16); k, v = kv.transpose(1, 2).split(D, dim=-1)
    T = sum(nqs); q = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16) * 1.5
    cu = torch.tensor([0] + list(torch.tensor(nqs).cumsum(0)), dtype=torch.int32, device=dev); L = torch.tensor(lens, dtype=torch.int32, device=dev); bt = bt.to(dev)
    # exact FP64 reference
    ref = torch.empty(T, H, D, dtype=torch.float64, device=dev); p0 = 0
    for s in range(n):
        idx = torch.arange(lens[s], device=dev); b = bt[s][idx // BS].long(); K = k[b, idx % BS].double().repeat_interleave(H // KH, 1); V = v[b, idx % BS].double().repeat_interleave(H // KH, 1)
        qq = q[p0:p0 + nqs[s]].double(); a = torch.einsum('qhd,khd->hqk', qq, K) * D ** -.5
        pos = lens[s] - nqs[s] + torch.arange(nqs[s], device=dev); a = a.masked_fill(idx[None, None] > pos[None, :, None], -torch.inf).softmax(-1)
        ref[p0:p0 + nqs[s]] = torch.einsum('hqk,khd->qhd', a, V); p0 += nqs[s]
    err = lambda o: ((o.double() - ref).norm() / ref.norm()).item()
    out = torch.empty_like(q)
    f = lambda: fa(q=q, k=k, v=v, out=out, cu_seqlens_q=cu, max_seqlen_q=max(nqs), seqused_k=L, max_seqlen_k=max(lens), softmax_scale=D ** -.5, causal=True, block_table=bt, softcap=0, window_size=None, fa_version=2)
    t = bench(f); print(f'== {name}: {n} seqs, {T} queries | FlashAttention {t:.3f} ms err {err(out):.2e}', flush=True)
    for c in cfgs:
        try:
            g = lambda: Q.gqa(q, k, v, out, cu, L, bt, max(nqs), D ** -.5, **c); out.zero_(); t = bench(g); print(f'{t:.3f} ms err {err(out):.2e} {c}', flush=True)
        except Exception as e: print('FAIL', c, str(e)[:200], flush=True)
R = random.randint
cf = [dict(HP=16, N=32, num_warps=4, num_stages=2)]
case('decode', [5] * 304, [R(140, 260) for _ in range(304)], cf)
nq = [5] * 170 + [R(138, 201) for _ in range(120)]
case('mixed', nq, [R(140, 260) if q == 5 else 36 for q in nq], [dict(HP=8, N=64, num_warps=4)])
