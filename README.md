# nemotron-asr-2500x

One hour of speech transcribed in about 1.5 seconds, on one GPU.

This repo runs [NVIDIA Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) (30B MoE + Mamba-2,
here a [Swiss German fine-tune in NVFP4](https://huggingface.co/Flurin17/nemotron-3.5-transcribe-swiss-german-nvfp4)) on unmodified vLLM 0.35.0,
with two new GPU kernels and a set of runtime patches for the RTX PRO 6000 Blackwell.

| 1x RTX PRO 6000, NVFP4 | Audio | Time (median) | Speed (median) | Best run |
|---|---|---:|---:|---:|
| Single file, 10–15 s segments | 61 min | **1.455 s** | **2,517x** | 2,550x |
| Single file, 13–20 s segments | 61 min | 1.514 s | 2,419x | 2,451x |
| Single file, 20–30 s segments | 61 min | 1.643 s | 2,228x | 2,261x |
| Test set, 5,750 clips | 12.7 h | **14.37 s** | **3,186x** | 3,240x |

Word error rate on that test set (All Swiss German Dialects Test Set) is **17.59%**, the mean of 6 runs (17.49–17.66%). The checkpoint's
model card reports 17.62% with a slower setup, so the speedups do not cost accuracy.

Time is measured from 16 kHz PCM in memory to all transcripts, after one warm-up run; 20 runs per single-file row, 5 for the test set.
Including FLAC decoding and segmentation on the CPU, the 61 min file takes 2.19 s. All raw timings are in
[`results/results.json`](results/results.json).

## Compared with published numbers

| | GPU | Precision | Speed |
|---|---|---|---:|
| **This repo, 12.7 h test set** | **RTX PRO 6000** | **NVFP4** | **3,186x** |
| **This repo, single 61 min file** | **RTX PRO 6000** | **NVFP4** | **2,517x** |
| [NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) (NIM, DFlash2) | RTX PRO 6000 | NVFP4 | up to 2,238x |
| [Simplismart](https://simplismart.ai/blog/nvidia-nemotron-3-5-transcribe), 768 concurrent requests | H100 | FP8 | 3,747x |
| [NVIDIA kernel paper](https://arxiv.org/abs/2611.20095v1) | H100 SXM | – | 4,345x |
| [NVIDIA kernel paper](https://arxiv.org/abs/2611.20095v1) | B200 | – | 6,367x |

These were measured on different audio with different setups, so read them as a rough guide. On the RTX PRO 6000 these are the fastest numbers I
have found (December 2026). The H100 and B200 results are faster in absolute terms.

## What made the difference

Same engine, same settings, only the decoder patches switched on one after another (61 min file, 10–15 s segments, median of 15 runs):

| | Time | Speed |
|---|---:|---:|
| vLLM kernels | 1.635 s | 2,240x |
| + fused Mamba-2 prefill | 1.536 s | 2,384x |
| + BF16 router gate | 1.486 s | 2,464x |
| + head-packed attention | 1.457 s | 2,513x |

**Fused Mamba-2 prefill** ([`fastasr/ssd_prefill.py`](fastasr/ssd_prefill.py), 2.36 → 0.58 ms per layer). vLLM computes the state-space scan in
five kernels. For every 128-token chunk they write the full Mamba state (64 heads x 64 x 128 = 2 MB in FP32) to memory, read it back, write it
again and read it again. Speech segments are only about 200 tokens long, so nearly all the time goes into moving states. The new kernel walks each
sequence in 32-token tiles and keeps the state in registers. Memory only sees the initial state and the final state.

**Head-packed attention** ([`fastasr/gqa_attention.py`](fastasr/gqa_attention.py), 0.44 → 0.076 ms per decode call). The model has 32 query heads on
2 key/value heads. During speculative decoding there are only 5 query tokens per sequence, but FlashAttention-2 starts one 128-row program per
sequence and query head and leaves it almost empty. The new kernel stacks 16 heads x 8 positions into one tile, so it needs 16x fewer programs
and key/value reads.

**BF16 router gate.** On this GPU vLLM runs the MoE router in FP32. The checkpoint stores those weights in BF16, so a BF16 matmul with FP32
accumulation uses exactly the same weights and is much cheaper.

Both kernels were checked against high-precision references (FP32 for the prefill, FP64 for attention). Their error is the same as that of the
kernels they replace.

**Everything around the kernels**, already active in the first row of the table above:

- ReplaySSM and a BF16 Mamba state, so decode steps rarely rewrite the state
- MTP speculative decoding with 4 draft tokens, NVFP4 draft experts, and a draft head limited to 24,832 likely tokens. The full model still checks every token against the full vocabulary.
- `torch.compile` plus CUDA graphs for the audio encoder
- the constant prompt prefix comes from the prefix cache; audio is never cached
- requests sorted by expected length and submitted in slices, so the GPU starts while the CPU is still preparing the rest

**Tried and dropped:** limiting the *target* vocabulary (WER rose to 18.26%), fusing the causal convolution into the prefill kernel as well (slower:
B and C get recomputed for all 8 heads of a group), 5 draft tokens, FlashInfer attention, and re-tuning the MoE kernels on real routing
(the autotuner was already within 1–3%).

## Use it

You need Linux and a Blackwell GPU of the RTX PRO 6000 class with 96 GB. The kernels are plain Triton, but only this GPU was tested.

```bash
pip install -r requirements.txt
hf download Flurin17/nemotron-3.5-transcribe-swiss-german-nvfp4 --local-dir nvfp4
python scripts/build_mtp_nvfp4.py nvfp4 nvfp4-mtp4     # NVFP4 draft experts; the rest is symlinked

ffmpeg -i talk.mp4 -ac 1 -ar 16000 talk.flac
python bench.py --model nvfp4-mtp4 --audio talk.flac --cut 10-15 --repeat 20 --transcript talk.json
```

```python
import soundfile as sf
from fastasr import FastASR

asr = FastASR('nvfp4-mtp4')
audio, _ = sf.read('talk.flac', dtype='float32')      # 16 kHz mono
for s in asr.transcribe(audio, min_s=20, max_s=30):
    print(f"{s['start']:7.1f}  {s['text']}")
```

The first start takes several minutes because kernels are compiled and tuned; later starts take about a minute. The first transcription is slower too.

- WER on your own data: `python bench.py --model nvfp4-mtp4 --manifest test.jsonl`, one `{"audio": ..., "text": ...}` per line.
- Kernel micro-benchmarks on synthetic data: `python benchmarks/bench_ssd.py` and `python benchmarks/bench_attention.py`.
- Switch patches off with `--patches`, e.g. `--patches encoder,draft_vocab` for the first row of the ablation.
- For another language, pass your own `prompt` and build a draft vocabulary with `scripts/build_draft_vocab.py`.

## Good to know

- **Segment length is a trade-off.** Shorter segments are faster but give the model less context. Compared with the broadcaster's edited subtitles, 20–30 s segments matched slightly better than 10–15 s ones. Use 20–30 s if quality matters more than the last 10% of speed.
- **Clock.** The GPU was pinned to 2,430 MHz (`sudo nvidia-smi -lgc 2430,2430`).
- **Pinned versions.** The patches hook into vLLM internals and will probably break on any version other than 0.35.0.
- **Driver.** The wheels need a CUDA 13.4 driver. On an older data-center driver (580 here), install the matching CUDA forward-compatibility package and put it on `LD_LIBRARY_PATH`; otherwise FlashAttention fails with "PTX was compiled with an unsupported toolchain".
- **Compile cache.** vLLM does not notice patches when it reuses compiled graphs. `FastASR` therefore uses its own cache directories; keep that in mind if you set `VLLM_CACHE_ROOT` yourself.
- **This is a throughput setup.** One file at a time from cold, or live streaming, is a different problem.
- The 61 min recording is a Swiss TV debate. It is copyrighted, so neither the audio nor its transcript is included.

## License

Code: [Apache 2.0](LICENSE). It builds on ideas and interfaces from [vLLM](https://github.com/vllm-project/vllm) and
[Mamba](https://github.com/state-spaces/mamba) (both Apache 2.0). Model weights have their own licenses; the Swiss German checkpoint is CC BY-NC 4.0.
