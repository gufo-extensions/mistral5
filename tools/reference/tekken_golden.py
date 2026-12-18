"""Write tests/fixtures/tekken_golden.json: Tekken encode/decode references.

usage: tekken_golden.py MODEL_DIR OUT.json

MODEL_DIR holds the checkpoint's tekken.json. IDs come from mistral-common
(2.0.0rc1, the version Mistral's vLLM fork requires); pieces from the `regex`
module with the pattern in tekken.json. Run with the workspace venv:
`python -I tools/reference/tekken_golden.py ...`.
"""

import json
import sys
from pathlib import Path

import regex
import mistral_common
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def text_cases():
    cases = {
        "empty": "",
        "nul": "\x00",
        "del": "\x7f",
        "tab": "\t",
        "lf": "\n",
        "lflf": "\n\n",
        "space": " ",
        "two_spaces": "  ",
        "space_digits": " 123",
        "seven_digits": "1234567",
        "hello": "Hello, World!\n\n  foo",
        "contraction": "don't",
        "camel": "camelCaseXMLHttp",
        "spaces_between": "a   b",
        "mixed_ws": "  \n\n\t x",
        "crlf": "\r\n",
        "nbsp": "  x",
        "separators": " \x1c\x1fx",
        "decimal_percent": "12.50%",
        "arabic_indic": "١٢٣٤",
        "emoji_bang": "\U0001F600!",
        "japanese": "日本語のテキスト",
        "special_inst": "[INST]",
        "special_think": "[THINK]",
        "special_bos": "<s>",
        "special_eos": "</s>",
        "special_calls": "[TOOL_CALLS]",
        "special_filler": "<SPECIAL_500>",
        "ws_mixed": " \t \n \r\n ",
        "sci": "3.14159e-10",
        "superscript_roman": "x² + Ⅻ ½",
        "combining": "é ́a 1́ é",
        "zwj_family": "\U0001F468‍\U0001F469‍\U0001F467",
        "flags_skin": "\U0001F1E9\U0001F1EA \U0001F44D\U0001F3FD",
        "scripts": "Latin Ελληνικά "
                   "Русский עברית "
                   "العربية हिन्दी "
                   "ไทย 한국어 コーヒー አማርኛ",
        "python": "def f(x):\r\n\tif x > 10:\r\n\t\treturn [i ** 2 for i in range(x)]\r\n\treturn None\n",
        "json": '{"name": "Paris", "temp": 22.5, "tags": ["a", "b"], "ok": true}',
        "url": "http://a.b/c",
        "path": "a/b/\n",
        "url_long": "https://example.com/path/to//resource?q=1&r=two#frag",
        "german": "Grüße aus München! Ärger über Öl?",
        "unicode_new": "\U0001FADC \U00011F00\U00011F01",
        "markdown": "## Title\n\n- item **bold** `code`\n\n```python\nprint(1)\n```\n",
        "punct_runs": "...!!!??? --- ___ /// \\\\ ''' \"\"\"",
    }
    for n in (1, 2, 3, 1023, 1024, 1025, 5000):
        cases[f"spaces_{n}_x"] = " " * n + "x"
        cases[f"spaces_{n}_end"] = "x" + " " * n
    for n in range(1, 11):
        cases[f"digits_{n}"] = "1234567890"[:n]
    cases["digits_1000"] = "".join(str(i % 10) for i in range(1000))
    cases["long_word"] = "ab" * 5000
    # Single pieces around tekken.cpp's switch from scans to a heap (128
    # bytes), from a fixed pseudo-random letter sequence.
    letters = "".join("etaoinshrdlucmfwypvbgkqjxz"[(i * 7919 + i // 3) % 26]
                      for i in range(400))
    for n in (120, 127, 128, 129, 130, 200, 400):
        cases[f"piece_{n}"] = letters[:n]
    cases["long_ws"] = " \t" * 2000 + "x"
    return cases


def main():
    model_dir = Path(sys.argv[1])
    out = Path(sys.argv[2])
    tekken_path = model_dir / "tekken.json"
    tok = MistralTokenizer.from_file(str(tekken_path))
    tekken = tok.instruct_tokenizer.tokenizer
    pattern = json.loads(tekken_path.read_text())["config"]["pattern"]
    compiled = regex.compile(pattern)

    encode = []
    for name, text in text_cases().items():
        ids = tekken.encode(text, bos=False, eos=False)
        pieces = compiled.findall(text)
        assert "".join(pieces) == text, name
        encode.append({"name": name, "text": text, "ids": ids,
                       "pieces": pieces if len(text) <= 2000 else None,
                       "decoded": tekken.decode(ids, special_token_policy=SpecialTokenPolicy.IGNORE)})

    # Decode: all specials (KEEP), split multi-byte characters, invalid bytes.
    specials = [tekken.decode([i], special_token_policy=SpecialTokenPolicy.KEEP) for i in range(1000)]
    euro = tekken.encode("€", bos=False, eos=False)
    byte_ids = lambda bs: [1000 + b for b in bs]  # the first 256 ranks are the single bytes
    decode = []
    for name, ids in {
        "euro_bytes": byte_ids(b"\xe2\x82\xac"),
        "euro_split_by_think": byte_ids(b"\xe2\x82") + [34] + byte_ids(b"\xac"),
        "truncated_3byte": byte_ids(b"\xe6\x97A"),
        "ff_fe": byte_ids(b"\xff\xfeA"),
        "surrogate": byte_ids(b"\xed\xa0\x80A"),
        "truncated_4byte": byte_ids(b"\xf0\x9f\x98A"),
        "overlong": byte_ids(b"\xc0\xafA"),
        "above_max": byte_ids(b"\xf4\x90\x80\x80A"),
        "truncated_end": byte_ids(b"\xe6\x97"),
        "mixed_specials": [1, 3] + tekken.encode("Hi", bos=False, eos=False) + [4, 2],
        "last_id": [262143],
    }.items():
        decode.append({"name": name, "ids": ids,
                       "ignore": tekken.decode(ids, special_token_policy=SpecialTokenPolicy.IGNORE),
                       "keep": tekken.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)})
    assert euro and tekken.decode(euro) == "€"

    out.write_text(json.dumps({
        "generator": "tools/reference/tekken_golden.py",
        "mistral_common": mistral_common.__version__,
        "vocab_size": tekken.n_words,
        "bos": tekken.bos_id, "eos": tekken.eos_id,
        "specials": specials,
        "encode": encode,
        "decode": decode,
    }, ensure_ascii=False, indent=1) + "\n")
    print(f"{out}: {len(encode)} encode, {len(decode)} decode cases")


if __name__ == "__main__":
    main()
