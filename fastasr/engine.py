"""Nemotron 3.5 Transcribe on vLLM 0.35.0, set up for maximum throughput on one RTX PRO 6000 Blackwell (SM120)."""
import gc
import json
import os
import pathlib

os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')   # the patches need the engine in this process
import numpy as np

SR = 16000
PROMPT = ('Transcribe this Swiss German speech into Swiss Standard German. Preserve the meaning and use Swiss '
          'spelling, punctuation and capitalization. Output only the transcript.')
DRAFT_VOCAB = str(pathlib.Path(__file__).with_name('draft_vocab_de.npy'))
CONFIG = dict(
    trust_remote_code=True, dtype='bfloat16', max_model_len=4096, seed=0, gpu_memory_utilization=0.85, limit_mm_per_prompt={'audio': 1},
    mm_processor_cache_gb=0, kv_cache_dtype='auto', max_num_seqs=304, max_num_batched_tokens=21504, enable_chunked_prefill=True,
    use_replayssm=True, mamba_backend='flashinfer', mamba_ssm_cache_dtype='bfloat16',
    enable_prefix_caching=True, prefix_match_unit=4, mamba_block_size=2048, enable_mamba_shared_prefix_checkpoint=True,
    compilation_config={'max_prefill_cudagraph_capture_tokens': 21504, 'max_decode_cudagraph_capture_requests': 304},
    speculative_config={'method': 'mtp', 'num_speculative_tokens': 4})

def segments(audio, min_s, max_s, frame=1600):
    """Cut at the quietest 100 ms between min_s and max_s. Returns [(start_sample, samples)]."""
    start = 0; out = []
    while len(audio) - start > max_s * SR:
        w = audio[start + int(min_s * SR):start + int(max_s * SR)]
        e = (w[:len(w) // frame * frame].reshape(-1, frame) ** 2).mean(axis=1)
        cut = start + int(min_s * SR) + int(e.argmin()) * frame + frame // 2
        out.append((start, audio[start:cut])); start = cut
    if len(audio) - start >= SR // 10: out.append((start, audio[start:]))
    return out

def load_estimate(clips):
    """Rough output-length estimate per clip: duration plus energy onsets (rises of the 20 ms envelope)."""
    out = []
    for a in clips:
        x = a[:len(a) // 320 * 320].reshape(-1, 320)[:, ::8]   # every 8th sample is enough for an envelope
        if not len(x): out.append(0.0); continue
        e = 10 * np.log10(np.einsum('ij,ij->i', x, x) / 40 + 1e-10); d = np.diff(e, prepend=e[0])
        out.append(len(a) / SR + 0.019 * float(np.where(d > 3, np.minimum(d, 9), 0).sum()))
    return out

def _check_gate_dtype(model):
    from safetensors import safe_open
    root = pathlib.Path(model); index = root / 'model.safetensors.index.json'
    if not index.exists(): return
    files = {k: v for k, v in json.loads(index.read_text())['weight_map'].items() if k.endswith('.gate.weight')}
    for name, file in files.items():
        with safe_open(root / file, 'pt') as f: dtype = f.get_slice(name).get_dtype()
        if dtype != 'BF16': raise ValueError(f"{name} is {dtype}; the 'gate' patch is only exact for BF16 gates")

class FastASR:
    def __init__(self, model, patches=None, prompt=PROMPT, draft_vocab=DRAFT_VOCAB, **config):
        """model: local checkpoint directory. patches: subset of patches.ALL (default all). config: overrides for CONFIG."""
        from . import patches as P
        enable = P.ALL if patches is None else tuple(patches)
        # vLLM keys its torch.compile cache on the config, not on patches: a graph compiled with the other gate dtype would be reused
        # and crash, so every variant gets its own directory (and never shares one with an unpatched vLLM).
        os.environ.setdefault('VLLM_CACHE_ROOT', os.path.expanduser('~/.cache/vllm-fastasr' + ('-bf16gate' if 'gate' in enable else '')))
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.P, self.SamplingParams = P, SamplingParams
        if 'gate' in enable: _check_gate_dtype(model)
        P.before_load(enable, draft_vocab)
        self.llm = LLM(model=model, disable_log_stats=False, **{**CONFIG, **config})
        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        text = tok.apply_chat_template([{'role': 'user', 'content': prompt + ' <|audio|>'}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        self.prompt_ids = tok.encode(text, add_special_tokens=False)
        before_audio = len(tok.encode(text[:text.index('<|audio|>')], add_special_tokens=False))
        n = (before_audio - 1) // 4 * 4   # whole match units of the constant text before the audio
        for _ in range(2): self.llm.generate([{'prompt_token_ids': self.prompt_ids[:n + 2]}], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
        P.after_load(self.llm, n)
        gc.collect(); gc.freeze()

    def _params(self, seconds, cache):
        n = min(512, int(seconds * 8) + 32)   # Swiss German needs ~4 tokens/s; the cap stops rare run-on loops
        if n not in cache:
            from vllm.sampling_params import RepetitionDetectionParams
            cache[n] = self.SamplingParams(temperature=0, max_tokens=n, repetition_detection=RepetitionDetectionParams(max_pattern_size=32, min_pattern_size=2, min_count=6))
        return cache[n]

    def transcribe_clips(self, clips, cuts=(4000, 14000, 28000, 42000)):
        """clips: list of 16 kHz float32 arrays (up to ~30 s each). cuts: cumulative prompt tokens after which a slice of requests
        is submitted; beyond the last cut, every 16,000 tokens. Returns vLLM request outputs in input order."""
        est = load_estimate(clips); order = sorted(range(len(clips)), key=lambda i: -est[i]); cache = {}
        reqs = [{'prompt_token_ids': self.prompt_ids, 'multi_modal_data': {'audio': clips[i]}, 'multi_modal_uuids': {'audio': f'{os.urandom(8).hex()}-{i}'}} for i in order]
        params = [self._params(len(clips[i]) / SR, cache) for i in order]
        tokens = np.cumsum([len(clips[i]) / 1280 + 13 for i in order]); cuts = list(cuts)
        while cuts and cuts[-1] + 16000 < tokens[-1]: cuts.append(cuts[-1] + 16000)
        gc.disable()   # no collector pauses while the GPU is fed
        try: done = self.P.generate(self.llm, reqs, params, [int((tokens < c).sum()) + 1 for c in cuts])
        finally: gc.enable()
        out = [None] * len(clips)
        for i, x in zip(order, done): out[i] = x
        return out

    def transcribe(self, audio, min_s=10, max_s=15):
        """audio: 16 kHz mono float32 array of any length. Returns [{'start', 'end', 'text'}]."""
        segs = segments(audio, min_s, max_s); out = self.transcribe_clips([a for _, a in segs])
        return [{'start': s / SR, 'end': (s + len(a)) / SR, 'text': x.outputs[0].text.strip()} for (s, a), x in zip(segs, out)]
