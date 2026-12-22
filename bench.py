"""Speed on one long file, and WER + speed on a test set.

python bench.py --model CKPT --audio hour.flac --cut 10-15 --cut 20-30 --repeat 20
python bench.py --model CKPT --manifest test.jsonl --repeat 5       # {"audio": "clip.wav", "text": "reference"} per line

gen_s: 16 kHz PCM in memory -> all transcripts. e2e_s: also file decoding and segmentation. The first run of a new shape
captures encoder graphs and is slower, so --warmup runs (default 1) are reported separately."""
import argparse
import json
import pathlib
import re
import statistics
import time
import unicodedata

import soundfile as sf

from fastasr import FastASR
from fastasr.engine import SR, segments

def read(path):
    a, sr = sf.read(path, dtype='float32')
    if sr != SR or a.ndim != 1: raise SystemExit(f'{path}: need 16 kHz mono, e.g. ffmpeg -i in.mp4 -ac 1 -ar 16000 out.flac')
    return a

def norm(t):
    t = re.sub(r'<[^>]+>', ' ', unicodedata.normalize('NFC', t).lower().replace('ß', 'ss'))
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', t)).strip().split()

def report(name, secs, gen, warm, **extra):
    m = statistics.median(gen)
    r = {'run': name, 'audio_s': round(secs, 1), 'warmup_s': warm, 'gen_s': gen, 'median_s': round(m, 3), 'median_rtfx': round(secs / m), 'best_s': min(gen), 'best_rtfx': round(secs / min(gen)), **extra}
    print('RESULT', json.dumps(r), flush=True); return r

def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--audio'); p.add_argument('--manifest')
    p.add_argument('--cut', action='append', help='MIN-MAX segment seconds, repeatable (default 10-15)'); p.add_argument('--repeat', type=int, default=10); p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--patches', help='comma separated subset of ssd,gate,attention,encoder,draft_vocab ("" = none)'); p.add_argument('--json'); p.add_argument('--transcript')
    a = p.parse_args(); asr = FastASR(a.model, None if a.patches is None else [x for x in a.patches.split(',') if x]); res = []
    if a.audio:
        for cut in a.cut or ['10-15']:
            lo, hi = map(float, cut.split('-')); gen, e2e = [], []
            for _ in range(a.warmup + a.repeat):
                t0 = time.perf_counter(); audio = read(a.audio); segs = segments(audio, lo, hi); t1 = time.perf_counter()
                out = asr.transcribe_clips([x for _, x in segs]); t2 = time.perf_counter(); gen.append(round(t2 - t1, 3)); e2e.append(round(t2 - t0, 3))
            w = a.warmup; res.append(report(f'{pathlib.Path(a.audio).name} {cut}s', len(audio) / SR, gen[w:], gen[:w], median_e2e_s=round(statistics.median(e2e[w:]), 3), segments=len(segs), truncated=sum(x.outputs[0].finish_reason == 'length' for x in out)))
        if a.transcript: json.dump([{'start': s / SR, 'end': (s + len(x)) / SR, 'text': o.outputs[0].text.strip()} for (s, x), o in zip(segs, out)], open(a.transcript, 'w'), ensure_ascii=False, indent=1)
    if a.manifest:
        from rapidfuzz.distance import Levenshtein
        root = pathlib.Path(a.manifest).parent; rows = [json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()]; clips = [read(root / r['audio']) for r in rows]; ref = [norm(r['text']) for r in rows]; gen, wer = [], []
        for _ in range(a.warmup + a.repeat):
            t = time.perf_counter(); out = asr.transcribe_clips(clips); gen.append(round(time.perf_counter() - t, 2))
            wer.append(round(100 * sum(Levenshtein.distance(r, norm(o.outputs[0].text)) for r, o in zip(ref, out)) / sum(map(len, ref)), 3))
        w = a.warmup; res.append(report(pathlib.Path(a.manifest).name, sum(map(len, clips)) / SR, gen[w:], gen[:w], clips=len(clips), wer=wer, mean_wer=round(statistics.mean(wer), 3)))
    if a.json: json.dump(res, open(a.json, 'w'), indent=1)

if __name__ == '__main__': main()
