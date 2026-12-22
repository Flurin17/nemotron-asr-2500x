"""Runtime patches for vLLM 0.35.0 (in-process engine, VLLM_ENABLE_V1_MULTIPROCESSING=0). Nothing in the vLLM package is edited.

before_load(...) must run before vllm.LLM is constructed, after_load(llm, n) once the prompt prefix is cached."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

ALL = ('ssd', 'gate', 'attention', 'encoder', 'draft_vocab')

def before_load(enable=ALL, draft_vocab=None):
    unknown = set(enable) - set(ALL)
    if unknown: raise ValueError(f'unknown patches: {sorted(unknown)}, choose from {ALL}')
    _allow_replayssm()
    _keep_prefill_whole()
    if 'ssd' in enable: _fused_ssd_prefill()
    if 'gate' in enable: _bf16_router_gate()
    if 'attention' in enable: _head_packed_attention()
    if 'encoder' in enable: _encoder_graphs()
    if 'draft_vocab' in enable and draft_vocab is not None: _trim_draft_vocab(draft_vocab)

# ---- decoder kernels -------------------------------------------------------------------------------------------------

def _fused_ssd_prefill():
    """Mamba-2 prefill through ssd_prefill.py, plugged into vLLM's FlashInfer prefill hook (FlashInfer's own fused prefill
    rejects SM120)."""
    import vllm.model_executor.layers.mamba.mamba_mixer2 as mm
    from .ssd_prefill import ssd_fused
    def prefill(x, dt, A, B, C, D, dt_bias, cu, out, state, slots, has):
        ssd_fused(x, dt, A, B, C, D.view(-1), dt_bias, cu, out, state, slots, has)
    mm.mamba_chunk_scan_flashinfer = prefill
    init = mm.MambaMixer2.__init__
    def patched(self, *a, **k): init(self, *a, **k); self.use_flashinfer_prefill = True
    mm.MambaMixer2.__init__ = patched

def _bf16_router_gate():
    """Router gate as BF16 x BF16 -> FP32 GEMM (vLLM's own cuBLAS tier) instead of an FP32 GEMM. Exact as long as the checkpoint
    stores the gate weights in BF16, which engine.py checks."""
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    init = GateLinear.__init__
    def patched(self, *a, **k):
        if k.get('force_fp32_compute'): k['force_fp32_compute'] = False; k['params_dtype'] = torch.bfloat16
        init(self, *a, **k)
    GateLinear.__init__ = patched

def _head_packed_attention():
    """gqa_attention.py for the plain causal paged case; everything else stays on FlashAttention."""
    import vllm.v1.attention.backends.flash_attn as fa
    from .gqa_attention import gqa
    stock = fa._FA4_DENSE_ATTENTION_KERNEL
    def kernel(*a, **k):
        q, w = k['q'], k['window_size']
        ok = (k['causal'] is True and k['block_table'] is not None and k['dynamic_causal'] is None and not k['softcap']
              and (w is None or max(w) < 0) and all(k[n] is None for n in ('alibi_slopes', 's_aux', 'mask_mod', 'aux_tensors'))
              and q.dim() == 3 and q.dtype == k['k'].dtype == torch.bfloat16 and q.shape[1] // k['k'].shape[2] >= 16)
        if not ok: return stock(*a, **k)
        m = int(k['max_seqlen_q'])
        cfg = dict(HP=16, N=32, num_warps=4, num_stages=2) if m <= 8 else dict(HP=8, N=64, num_warps=4, num_stages=1)
        gqa(q, k['k'], k['v'], k['out'].view(q.shape), k['cu_seqlens_q'], k['seqused_k'], k['block_table'], m, k['softmax_scale'], **cfg)
    fa._FA4_DENSE_ATTENTION_KERNEL = kernel

# ---- speculative decoding --------------------------------------------------------------------------------------------

def _allow_replayssm():
    """vLLM's ReplaySSM (no Mamba state rewrite per decode step) works for this model but is not declared for it. The flag is read from
    a model-info cache built in a subprocess, so override the config property as well as the class."""
    from vllm.config.model import ModelConfig
    from vllm.model_executor.models import nemotron3_5_transcribe as m
    stock = ModelConfig.supports_replayssm.fget
    ModelConfig.supports_replayssm = property(lambda self: self.architecture == 'Nemotron3_5TranscribeForConditionalGeneration' or stock(self))
    m.Nemotron3_5TranscribeForConditionalGeneration.supports_replayssm = True

def _trim_draft_vocab(path):
    """The MTP *draft* head only scores the token IDs in `path`. The target head keeps the full vocabulary, so a missing token
    costs a rejected draft, never a different transcript. (Trimming the target head too cost 0.6 points of WER.)"""
    from vllm.model_executor.models import nemotron3_5_transcribe as m
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    head = {}; load = GPUModelRunner.load_model
    def load_model(self, *a, **k):
        r = load(self, *a, **k); w = self.model.language_model.lm_head.weight
        ids = torch.from_numpy(np.load(path)).to(w.device); head['ids'], head['w'] = ids, w.data[ids].contiguous()
        return r
    GPUModelRunner.load_model = load_model
    for c in list(vars(m).values()):
        if not (isinstance(c, type) and c.__module__ == m.__name__ and 'MTP' in c.__name__.upper() and 'compute_logits' in vars(c)): continue
        stock = c.compute_logits
        def compute_logits(self, h, _stock=stock):
            if not head: return _stock(self, h)
            out = torch.full((*h.shape[:-1], self.lm_head.org_vocab_size), -torch.inf, dtype=h.dtype, device=h.device)
            return out.index_copy_(-1, head['ids'], F.linear(h, head['w']))
        c.compute_logits = compute_logits

# ---- scheduler / CPU side --------------------------------------------------------------------------------------------

def _keep_prefill_whole():
    """vLLM splits Mamba prefills so it can checkpoint the state at the prompt tail. Every audio is unique, so those checkpoints
    can never be hit: once the constant text prefix comes from the cache, prefill the rest in one go."""
    from vllm.v1.core.sched.scheduler import Scheduler
    stock = Scheduler._mamba_block_aligned_split
    def split(self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
        if request.num_computed_tokens + num_new_local_computed_tokens >= 16: return num_new_tokens
        return stock(self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
    Scheduler._mamba_block_aligned_split = split

class _Prefix:
    """View of a request that ends right after the constant prefix, so only those blocks get hashed."""
    def __init__(self, r, n): self._r, self.num_tokens = r, n
    def __getattr__(self, k): return getattr(self._r, k)

def after_load(llm, prefix_tokens):
    """Hash only the reusable prompt prefix, and skip deep copies of SamplingParams (each request already has its own)."""
    from vllm import SamplingParams
    from vllm.v1.core.block_pool import BlockPool
    SamplingParams.clone = lambda self: copy.copy(self)
    core = llm.llm_engine.engine_core.engine_core; hasher = core.request_block_hasher
    if hasher is None: return
    unit, look, n = core.scheduler.hash_block_size, core.scheduler.num_hash_lookahead_tokens, prefix_tokens
    core.request_block_hasher = lambda r: [] if len(r.block_hashes) * unit >= n or r.num_tokens < n + look else hasher(_Prefix(r, n + look))
    stock = BlockPool.cache_partial_block
    def cache_partial_block(self, request, block, num_tokens, *a, **k):
        return None if num_tokens > len(request.block_hashes) * unit else stock(self, request, block, num_tokens, *a, **k)
    BlockPool.cache_partial_block = cache_partial_block

def generate(llm, reqs, params, cuts):
    """llm.generate, but requests are added in slices (ending at the indices in `cuts`) with one engine step after each, so the GPU
    starts on the first slice while the remaining requests are still being prepared on the CPU."""
    from vllm import RequestOutput
    kw = dict(use_tqdm=False, lora_request=None, priority=None, tokenization_kwargs=None, mm_processor_kwargs=None)
    a = 0; early = []
    for b in cuts:
        if not a < b < len(reqs): continue
        llm._add_completion_requests(prompts=reqs[a:b], params=params[a:b], **kw); a = b
        early += [x for x in llm.llm_engine.step() if x.finished]
    llm._add_completion_requests(prompts=reqs[a:], params=params[a:], **kw)
    return sorted(early + llm._run_engine(use_tqdm=False, output_type=RequestOutput), key=lambda x: int(x.request_id))

# ---- audio encoder ---------------------------------------------------------------------------------------------------

class LayerGraphs:
    """CUDA graphs over the packed, torch.compiled encoder layers. Frames are padded to a bucket and the sequence offsets with
    empty sequences, so padding is never attended to and is dropped afterwards."""
    MAX_LEN, MAX_GRAPHS = 512, 256
    def __init__(self): self.g = {}; self.pool = None
    def run(self, layers, h, packed, cos, sin):
        up = lambda n, m: (n + m - 1) // m * m
        n, q = h.shape[0], packed.cu_seqlens.shape[0]
        if packed.sequence_lengths is not None or int(packed.max_seqlen) > self.MAX_LEN: return None
        N, Q = up(n, 256 if n > 2048 else 128), up(q, 32) + 1
        key = (id(layers), N, Q); e = self.g.get(key)
        if e is None:
            if len(self.g) >= self.MAX_GRAPHS: return None
            z = lambda t, m: torch.zeros((m, *t.shape[1:]), dtype=t.dtype, device=t.device)
            e = self.g[key] = dict(h=z(h, N), cos=z(cos, N), sin=z(sin, N), cu=z(packed.cu_seqlens, Q))
        e['h'][:n].copy_(h); e['cos'][:n].copy_(cos); e['sin'][:n].copy_(sin)
        e['cu'][:q].copy_(packed.cu_seqlens); e['cu'][q:].fill_(n)
        if 'graph' not in e:
            p = copy.copy(packed)
            object.__setattr__(p, 'cu_seqlens', e['cu']); object.__setattr__(p, 'max_seqlen', torch.tensor(self.MAX_LEN, dtype=torch.int32))
            def body():
                x = e['h']
                for l in layers: x = l(x, p, e['cos'], e['sin'])
                return x
            body(); torch.cuda.synchronize()
            if self.pool is None: self.pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool): out = body()
            torch.cuda.synchronize(); e['graph'], e['out'], e['keep'] = g, out, p
        e['graph'].replay()
        return e['out'][:n]

def _encoder_graphs():
    from vllm.model_executor.models import nemotron3_5_transcribe_audio as A
    graphs = LayerGraphs()
    def forward(self, x, lengths, bypass_pre_encode=False, lengths_cpu=None):
        if not bypass_pre_encode:
            x, lengths = self.pre_encode(x, lengths)
            if lengths_cpu is not None: lengths_cpu = self.pre_encode.output_lengths(lengths_cpu)
        lengths = lengths.to(torch.int64)
        if lengths_cpu is None: lengths_cpu = lengths.cpu()
        B, T, W = x.shape; out = x.new_zeros(B * T, W); packed = self.pack(lengths_cpu, T, x.device)
        if packed.rows.numel():
            h = x.reshape(-1, W).index_select(0, packed.rows)
            if self.xscale: h = h * self.xscale
            h = self.embed_norm(h); cos, sin = self.rope.cos_sin(T, x.dtype, x.device)
            cos = cos.index_select(0, packed.positions).unsqueeze(1); sin = sin.index_select(0, packed.positions).unsqueeze(1)
            if not getattr(self, '_compiled', False):
                self._compiled = True
                for l in self.layers: l.compile(dynamic=True)
            r = graphs.run(self.layers, h, packed, cos, sin)
            if r is None:
                r = h
                for l in self.layers: r = l(r, packed, cos, sin)
            out.index_copy_(0, packed.rows, self.final_norm(r))
        return out.view(B, T, W).transpose(1, 2), lengths
    A.TransformerEncoder.forward = forward
