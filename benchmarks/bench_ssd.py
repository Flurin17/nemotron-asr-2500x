"""Fused Mamba-2 prefill vs vLLM's five-stage pipeline: time, and error against the same pipeline in FP32. Synthetic data; includes
1-3 token sequences and sequences with and without an initial state."""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import random, time, torch
from fastasr.ssd_prefill import ssd_fused
from vllm.model_executor.layers.mamba.ops.ssd_combined import mamba_chunk_scan_combined_varlen as stock
torch.manual_seed(0); random.seed(0); torch.set_default_device('cuda')
L, H, G, HD, N, bf = 21504, 64, 8, 64, 128, torch.bfloat16
x, B, C = torch.randn(L, H, HD).to(bf), torch.randn(L, G, N).to(bf), torch.randn(L, G, N).to(bf)
dt, bias, D = (torch.randn(L, H) - 1).to(bf), (torch.rand(H) * 4 - 6).to(bf), torch.randn(H).to(bf); A = -(torch.rand(H) * 15 + 1)
cu = [0, 1, 3, 6]
while cu[-1] < L: cu.append(min(L, cu[-1] + random.randint(138, 201)))
n = len(cu) - 1; ch, last, sq = [0], [], []
for i in range(n):
    p = cu[i]
    while p < cu[i + 1]: p = min(p + 128, cu[i + 1]); ch.append(p); sq.append(i)
    last.append(len(ch) - 2)
I = lambda v: torch.tensor(v, dtype=torch.int32); cu, ch, last, sq = I(cu), I(ch), I(last), I(sq)
has = torch.rand(n) < .7; slots = torch.randperm(n) + 1   # slot 0 is vLLM's null block
s0 = (torch.randn(n + 1, H, HD, N) * .05).to(bf)
def run_stock(p):
    s = s0.to(p, copy=True); o = torch.empty(L, H, HD, dtype=p); init = torch.where(has[:, None, None, None], s[slots], 0)
    stock(x.to(p), dt, A, B.to(p), C.to(p), chunk_size=128, D=D, z=None, dt_bias=bias, seq_idx=sq, cu_seqlens=cu, cu_chunk_seqlens=ch, last_chunk_indices=last, initial_states=init,
          dt_softplus=True, dt_limit=(0.0, float('inf')), out=o, state_dtype=p, final_states_out=s, final_state_indices=slots)
    return o, s
def run_fused():
    s = s0.clone(); o = torch.empty(L, H, HD, dtype=bf); ssd_fused(x, dt, A, B, C, D, bias, cu, o, s, slots, has); return o, s
def ms(f, k=40):
    for _ in range(3): f()
    t = []
    for _ in range(k): torch.cuda.synchronize(); a = time.perf_counter(); f(); torch.cuda.synchronize(); t.append(time.perf_counter() - a)
    return sorted(t)[k // 2] * 1e3
err = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
ref = run_stock(torch.float32); copy = ms(lambda: s0.clone())   # both timings include one state copy; subtract it
for name, f in (('vLLM 5-stage', lambda: run_stock(bf)), ('fused', run_fused)):
    o, s = f(); print(f'{name:13s} {ms(f) - copy:.3f} ms   error vs FP32: output {err(o, ref[0]):.2e}, final state {err(s[slots], ref[1][slots]):.2e}')
    worst = max(err(o[cu[i]:cu[i + 1]], ref[0][cu[i]:cu[i + 1]]) for i in range(n)); assert worst < .05, worst
