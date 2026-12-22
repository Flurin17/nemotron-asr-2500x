"""Token IDs the MTP draft head may propose: every token seen in a text file, plus special, byte and single-character tokens.
usage: build_draft_vocab.py CHECKPOINT_DIR text.txt OUT.npy"""
import sys
import unicodedata
import numpy as np
from transformers import AutoTokenizer

if len(sys.argv) != 4: raise SystemExit(__doc__)
t = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True); V = 131072
lines = open(sys.argv[2], encoding='utf-8').read().split('\n'); ids = set(t.all_special_ids) | set(range(1000)); latin = []
for k in range(0, len(lines), 2000):
    for x in t(lines[k:k + 2000], add_special_tokens=False)['input_ids']: ids.update(x)
for i in range(V):
    p, s = t.convert_ids_to_tokens(i), t.decode([i])
    if p and len(p) == 1: ids.add(i)
    elif s and '\ufffd' not in s and all(c.isascii() or unicodedata.name(c, '').startswith('LATIN') for c in s): latin.append(i)
ids = {i for i in ids if i < V}; pad = (i for i in latin if i not in ids)
while len(ids) % 256: ids.add(next(pad))   # odd sizes fall onto a slow GEMM kernel
np.save(sys.argv[3], np.array(sorted(ids), dtype=np.int64)); print(len(ids), 'of', V)
