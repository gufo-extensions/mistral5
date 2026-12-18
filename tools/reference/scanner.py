"""Hand-written pre-tokenizer equivalent to the Tekken v15 pattern, checked
against the `regex` module on random strings (characters assigned in the
Unicode version of both unicodedata and regex)."""
import random
import sys
import unicodedata

import regex

WS = {0x9, 0xA, 0xB, 0xC, 0xD, 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000}


def cat(c):
    return unicodedata.category(c)


def is_L(c): return cat(c)[0] == "L"
def is_N(c): return cat(c)[0] == "N"
def is_M(c): return cat(c)[0] == "M"
def is_S(c): return ord(c) in WS
def is_U(c): return cat(c) in ("Lu", "Lt", "Lm", "Lo") or is_M(c)
def is_W(c): return cat(c) in ("Ll", "Lm", "Lo") or is_M(c)
def is_P(c): return c not in "\r\n" and not is_L(c) and not is_N(c)
def is_Q(c): return not is_S(c) and not is_L(c) and not is_N(c)


def uw(s, j):
    """End of U*W+ at j (Perl semantics), or -1."""
    n = len(s)
    k = j
    while k < n and is_U(s[k]):
        k += 1
    # backtrack U* until a W follows
    while k >= j:
        if k < n and is_W(s[k]):
            e = k
            while e < n and is_W(s[e]):
                e += 1
            return e
        k -= 1
    return -1


def uplus_wstar(s, j):
    n = len(s)
    k = j
    while k < n and is_U(s[k]):
        k += 1
    if k == j:
        return -1
    while k < n and is_W(s[k]):
        k += 1
    return k


def match_at(s, i):
    n = len(s)
    c = s[i]
    # A1 / A2: optional one P char, then letters
    for alt in (uw, uplus_wstar):
        if is_P(c) and i + 1 < n:
            e = alt(s, i + 1)
            if e != -1:
                return e
        e = alt(s, i)
        if e != -1:
            return e
    # A3 digits in groups of three from the right (A4 is unreachable)
    if is_N(c):
        e = i
        while e < n and is_N(s[e]):
            e += 1
        return i + ((e - i - 1) % 3) + 1
    # A5: ' '? Q+ [\r\n/]*
    j = i + 1 if c == " " and i + 1 < n and is_Q(s[i + 1]) else i
    if is_Q(s[j]):
        e = j
        while e < n and is_Q(s[e]):
            e += 1
        while e < n and s[e] in "\r\n/":
            e += 1
        return e
    # whitespace run
    assert is_S(c), (i, c)
    e = i
    while e < n and is_S(s[e]):
        e += 1
    # A6: \s*[\r\n]+ -> up to and including the last CR/LF of the run
    last = max((k for k in range(i, e) if s[k] in "\r\n"), default=-1)
    if last != -1:
        return last + 1
    # A7: \s+(?!\S)
    if e == n:
        return e
    if e - i >= 2:
        return e - 1
    # A8: \s+ (single char here)
    return e


def scan(s):
    out, i = [], 0
    while i < len(s):
        e = match_at(s, i)
        out.append(s[i:e])
        i = e
    return out


if __name__ == "__main__":
    import json
    pat = json.load(open(sys.argv[1]))["config"]["pattern"]
    rx = regex.compile(pat)
    rng = random.Random(1)
    pools = [" \t\r\n\x0b\x0c\x85\xa0 　\x1c", "aZéÉǅʰ中ـ́ः⃝", "0123٣²Ⅻ½", "!\"#/.,'-{}[]+=~€😀​﻿\x00"]
    allchars = "".join(pools)
    # plus random assigned code points
    extra = [chr(c) for c in rng.sample(range(0x20, 0x30000), 20000) if cat(chr(c)) not in ("Cn", "Cs", "Co")]
    bad = 0
    N = 30000
    for t in range(N):
        L = rng.randint(1, 24)
        s = "".join(rng.choice(allchars) if rng.random() < 0.85 else rng.choice(extra) for _ in range(L))
        a = scan(s)
        b = rx.findall(s)
        if a != b:
            bad += 1
            if bad < 10:
                print("MISMATCH", repr(s), a, b)
    print("checked", N, "mismatches", bad, "unicodedata", unicodedata.unidata_version)
