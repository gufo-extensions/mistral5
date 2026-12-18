"""Independent reference re-implementation of Tekken encode (json + regex only).

Mirrors mistral_common Tekkenizer.encode (tiktoken encode_ordinary + offset)
for spec examples. Not mistral-common itself.
"""
import base64
import json
import sys

import regex


class RefTekken:
    def __init__(self, path):
        d = json.load(open(path, encoding="utf-8"))
        cfg = d["config"]
        self.cfg = cfg
        self.n_special = cfg["default_num_special_tokens"]
        inner = cfg["default_vocab_size"] - self.n_special
        vocab = d["vocab"][:inner]
        self.ranks = {}
        self.id2bytes = []
        for i, x in enumerate(vocab):
            assert x["rank"] == i
            b = base64.b64decode(x["token_bytes"])
            assert i >= 256 or b == bytes([i])
            self.ranks[b] = i
            self.id2bytes.append(b)
        assert len(self.ranks) == len(vocab)
        self.special = {t["rank"]: t["token_str"] for t in d["special_tokens"]}
        for i in range(len(d["special_tokens"]), self.n_special):
            self.special[i] = f"<SPECIAL_{i}>"
        self.special_rev = {v: k for k, v in self.special.items()}
        self.pat = regex.compile(cfg["pattern"])

    def _bpe(self, piece):
        ranks = self.ranks
        if piece in ranks:
            return [ranks[piece]]
        MAX = 1 << 62
        parts = []
        for i in range(len(piece) - 1):
            parts.append([i, ranks.get(piece[i:i + 2], MAX)])
        parts.append([len(piece) - 1, MAX])
        parts.append([len(piece), MAX])

        def get_rank(i):
            if i + 3 < len(parts):
                return ranks.get(piece[parts[i][0]:parts[i + 3][0]], MAX)
            return MAX

        while True:
            mi, mr = -1, MAX
            for i in range(len(parts) - 1):
                if parts[i][1] < mr:
                    mr, mi = parts[i][1], i
            if mr == MAX:
                break
            i = mi
            if i > 0:
                parts[i - 1][1] = get_rank(i - 1)
            parts[i][1] = get_rank(i)
            del parts[i + 1]
        return [ranks[piece[parts[i][0]:parts[i + 1][0]]] for i in range(len(parts) - 1)]

    def pieces(self, s):
        return [m.group(0) for m in self.pat.finditer(s)]

    def encode(self, s):
        out = []
        for p in self.pieces(s):
            out.extend(r + self.n_special for r in self._bpe(p.encode("utf-8")))
        return out

    def sp(self, name):
        return self.special_rev[name]

    def piece_str(self, tid):
        if tid < self.n_special:
            return self.special[tid]
        return self.id2bytes[tid - self.n_special].decode("utf-8", errors="replace")


if __name__ == "__main__":
    t = RefTekken(sys.argv[1])
    for s in sys.argv[2:]:
        ids = t.encode(s)
        print(repr(s), t.pieces(s), ids, [t.piece_str(i) for i in ids])
