# Mistral 5 Nano: Tekken tokenizer and v15 chat encoding

Implementation spec for a C++ re-implementation (no Python at run time) of the
tokenizer and the instruct ("chat template") encoding of Mistral 5 Nano
Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`). It covers encode and
decode, chat rendering (reasoning effort, tools, tool calls, tool results,
images, reasoning blocks), output parsing, the request rules that change
tokens, and a list of golden cases.

Written 2026-12-17. Points marked **OPEN** are not settled; each says what was
checked.

## 0. Sources and citation keys

| Key | What | Where it was read |
| --- | --- | --- |
| `TJ` | `tekken.json` of `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `9cd610c3` (33,528,416 bytes, sha256 `27aeaa4a…f1bb70c`, checked against the HF blob name) | HF cache snapshot, read with `json` only |
| `params.json`, `README` | same repository | the checkpoint |
| `MC/…` | `mistral_common/…` of mistral-common **2.0.0rc1** (the wheel the vLLM fork pins) | the wheel's sources |
| `VLLM/…` | Mistral files of the vLLM fork named in the README, `github.com/mistral/Mistral5-NemoChonk-Preview` @ `16916ca8` (parser, tokenizer wrapper, renderer) | `vllm_parser_mistral.py`, `vllm_tokenizers_mistral.py`, `vllm_renderers_mistral.py` |
| `REF/…` | Scripts written for this spec (json + `regex` only, no mistral-common): `reftok.py` (encoder mirroring tiktoken) and `scanner.py` (hand-written pre-tokenizer), kept in `tools/reference/`; a cross-check BPE built with HF `tokenizers` from the ranks and the worked-example scripts were not kept | `tools/reference/` |

The repository has no `tokenizer_config.json` and no chat template: the file
list is `params.json`, `tekken.json`, `README.md`, `LICENSE.md`, safetensors
(the Hugging Face file list). The README serves it with vLLM `--tokenizer-mode
mistral --reasoning-parser mistral --tool-call-parser mistral` (README:220-226),
so **mistral-common's Python encoder is the reference**, not a Jinja template.
The README calls the tokenizer "n4-v6 (~262k vocabulary)" (README:85); the file
itself declares version `v15`.

All token IDs in this document were first computed with `REF/reftok.py`, an
independent re-implementation, and agreed with a second BPE (HF `tokenizers`
with Oniguruma regex) on 26 varied segments. The fixtures of section 6, written
with mistral-common 2.0.0rc1 itself, have since confirmed them: every example
of 3.8 matches.

---

## 1. Tekken

### 1.1 File layout (`TJ`)

Top-level keys: `config`, `vocab`, `special_tokens`, `image`,
`model_settings_builder`. There is no `audio` key.

```
config = {
  "pattern": "<regex, see 1.3>",
  "num_vocab_tokens": 262144,          // unused by the code (MC/tokens/tokenizers/tekken.py:66,73)
  "default_vocab_size": 262144,        // total IDs, specials included (tekken.py:342)
  "default_num_special_tokens": 1000,  // (tekken.py:343)
  "version": "v15"
}
vocab[i]          = {"rank": i, "token_bytes": base64, "token_str": str|null}   // 261,144 entries
special_tokens[i] = {"rank": i, "token_str": str, "is_control": bool}           // 1,000 entries
image = {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2}
model_settings_builder = {
  "reasoning_effort": {"type": "enum", "accepts_none": true, "default": "high", "values": ["low","high","max"]},
  "json_schema":      {"type": "json_schema", "accepts_none": false, "default": null}
}
```

Facts checked on the file:

- `vocab[i].rank == i` for all entries; the first 256 entries are the single
  bytes 0x00..0xFF in order; all `token_bytes` are distinct
  (asserted by `_reload_mergeable_ranks`, tekken.py:672-705, assertion on the
  first 256 at :699).
- `token_str` is `null` for 2,468 entries and must not be used. Always use
  `token_bytes`. 2,340 entries beyond the first 256 are not complete UTF-8 on
  their own (byte fragments).
- The longest token is 1024 spaces (rank 128398, ID 129398). Rank 256 is two
  spaces (ID 1256).
- `special_tokens[i].rank == i`. No special `token_str` occurs as the bytes of
  a vocab entry.
- `is_control` is `false` only for `[THINK]` (34) and `[/THINK]` (35). The code
  never uses `is_control` for encode or decode decisions; vLLM keeps exactly
  these two tokens plus `[TOOL_CALLS]`/`[ARGS]` when it skips specials
  (VLLM/vllm_tokenizers_mistral.py:515-564).

### 1.2 ID space and the 262,144 reconciliation

```
ID 0 .. 999         special token with rank == ID
ID 1000 .. 262143   regular token, rank = ID - 1000, bytes = base64decode(vocab[rank].token_bytes)
```

- 1,000 specials plus 261,144 BPE ranks give 262,144 IDs, which equals
  `default_vocab_size` and `params.json` `vocab_size` 262144.
- The constructor keeps `vocab[:default_vocab_size - num_special]` (tekken.py:211-216). Here that is all 261,144 entries.
- It asserts `vocab_size <= len(vocab) + num_special` (tekken.py:185).
- `<SPECIAL_{i}>` fillers (tekken.py:137, :198-206) would complete a short
  special list. This file needs none: all 1,000 entries are present.
- 972 of them are literally named `<SPECIAL_{rank}>`.
- `encode` adds 1000 to every tiktoken rank (tekken.py:491).

Named special tokens (all others are `<SPECIAL_n>`):

| ID | String | ID | String | ID | String |
| --- | --- | --- | --- | --- | --- |
| 0 | `<unk>` | 10 | `[IMG]` | 19 | `[TOOL_CONTENT]` |
| 1 | `<s>` (BOS) | 11 | `<pad>` | 24 | `[AUDIO]` |
| 2 | `</s>` (EOS) | 12 | `[IMG_BREAK]` | 25 | `[BEGIN_AUDIO]` |
| 3 | `[INST]` | 13 | `[IMG_END]` | 32 | `[ARGS]` |
| 4 | `[/INST]` | 14 | `[PREFIX]` | 33 | `[CALL_ID]` (unused in v15) |
| 5 | `[AVAILABLE_TOOLS]` | 15 | `[MIDDLE]` | 34 | `[THINK]` |
| 6 | `[/AVAILABLE_TOOLS]` | 16 | `[SUFFIX]` | 35 | `[/THINK]` |
| 7 | `[TOOL_RESULTS]` | 17 | `[SYSTEM_PROMPT]` | 36 | `[MODEL_SETTINGS]` |
| 8 | `[/TOOL_RESULTS]` | 18 | `[/SYSTEM_PROMPT]` | 37 | `[/MODEL_SETTINGS]` |
| 9 | `[TOOL_CALLS]` | | | | |

- BOS, EOS, PAD and UNK are looked up by string (tekken.py:424-442).
- The image IDs agree with `params.json`: `vision_encoder.image_token_id` 10, `image_break_token_id` 12, `image_end_token_id` 13.

### 1.3 Pre-tokenization

The pattern, verbatim from `TJ` `config.pattern` (o200k-style without the
contraction alternatives; digits in groups of three counted from the right):

```
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

How it runs:

- The engine is tiktoken, which compiles the pattern with Rust `fancy-regex`
  (tekken.py:217-222). `Encoding(pat_str=pattern, special_tokens={})`.
- Matching is Perl-style: leftmost-first, backtracking.
- Pieces are the consecutive matches from the start of the string. The pattern
  covers every code point (the last alternative takes any whitespace, and every
  other character falls into a class), so there are no gaps.

Character classes (Unicode General Category; `\s` = Unicode `White_Space`):

| Name | Definition |
| --- | --- |
| `L` | Lu, Ll, Lt, Lm, Lo |
| `N` | Nd, Nl, No (so `²`, `Ⅻ`, `½`, `٣` are digits) |
| `M` | Mn, Mc, Me |
| `U` | Lu, Lt, Lm, Lo, M ("upper-ish") |
| `W` | Ll, Lm, Lo, M ("lower-ish"; Lm, Lo and M are in both U and W) |
| `P` | not CR, not LF, not L, not N (includes spaces, tabs, punctuation, M) |
| `Q` | not `\s`, not L, not N |
| `S` (`\s`) | exactly these 25 code points: U+0009–U+000D, U+0020, U+0085, U+00A0, U+1680, U+2000–U+200A, U+2028, U+2029, U+202F, U+205F, U+3000 |

The `S` set comes from Python `regex` (2026.11.30), enumerated over all code
points.
- It is the Unicode `White_Space` property, which is also what Rust
  `regex-syntax` uses for `\s` in Unicode mode.
- U+001C–U+001F are **not** `\s` here, although Python `str.isspace` and `re`
  treat them as space.
- U+200B, U+180E and U+FEFF are not `\s` either.

Do not rely on a regex engine's own `\s`: engines define it differently (for
PCRE2 in UCP mode, check U+0085 and U+001C–U+001F). Spell the class out.

**Reference scanner (linear time, no regex engine).**
- At position `i` with code point `c`, try the alternatives in order and take the first that matches. This is `REF/scanner.py`.
- It agrees with the regex on 30,000 random strings drawn from tricky pools (whitespace kinds, marks, Lm/Lo, digit kinds, symbols, emoji, ZWSP, BOM, NUL) plus random assigned code points, with 0 mismatches:

```
A1  P? U* W+   (Perl semantics) — if c∈P and i+1<n, try UW(i+1); else / on failure try UW(i)
       UW(j): k = end of the maximal U-run from j; then step k back (k = run end, run end-1, …, j)
              until s[k] ∈ W; return end of the maximal W-run from that k; fail if none
A2  P? U+ W*   — same P? handling; U+ maximal (≥1), then W* maximal
A3  N{1,3}(?=(?:N{3})*(?!N)) — L = length of the maximal N-run at i; match (L-1)%3+1 code points
A4  N{1,2}     — unreachable (A3 always succeeds on a digit)
A5  ' '? Q+ [\r\n/]* — take a literal U+0020 only if the next char is in Q; then the maximal Q-run,
       then the maximal run of CR/LF/'/'
A6  S* [\r\n]+ — let the maximal S-run be [i,e); if it contains CR or LF, match up to and including
       the last CR/LF in the run
A7  S+(?!\S)   — if e == end of text: match [i,e); else if e-i ≥ 2: match [i,e-1)
A8  S+         — match the single whitespace char [i,i+1)
```

Examples (pieces → IDs; `REF/reftok.py`):

| Input | Pieces | IDs |
| --- | --- | --- |
| `" 123"` | `" "`, `"123"` | 1032, 9768 |
| `"1234567"` | `"1"`, `"234"`, `"567"` | 1049, 16557, 28299 |
| `"Hello, World!\n\n  foo"` | `Hello`,`,`,` World`,`!\n\n`,` `,` foo` | 21424, 1044, 10945, 3855, 1032, 54714 |
| `"don't"` | `don`, `'t` | 24576, 3218 |
| `"camelCaseXMLHttp"` | `camel`, `Case`, `XMLHttp` | 14088, 1314, 11723, 31743, 9070 |
| `"a   b"` | `a`, `"  "`, `" b"` | 1097, 1256, 1308 |
| `"  \n\n\t x"` | `"  \n\n"`, `"\t"`, `" x"` | 57708, 1009, 1875 |
| `"\r\n"` | `"\r\n"` | 1013, 1010 |
| `"  x"` | `" "`, `" x"` | 11551, 11551, 1120 |
| `" \x1c\x1fx"` | `" \x1c\x1f"`, `x` | 1032, 1028, 1031, 1120 |
| `"12.50%"` | `12`,`.`,`50`,`%` | 1690, 1046, 2057, 1037 |
| `"١٢٣٤"` | `١`, `٢٣٤` | 6706, 69108, 11240 |
| `"😀!"` | `"😀!"` | 86012, 1128, 1033 |
| `"日本語のテキスト"` | one piece | 238579, 5760, 248257 |

**OPEN (Unicode version):** the Unicode version of the category tables
behind tiktoken's `fancy-regex` / `regex-syntax` build was not checked (tiktoken
is not in the workspace). Python's `unicodedata` here is 16.0.0, and the random
check used only code points that version assigns. Results can differ only for
code points assigned in a different Unicode version. Use Unicode 16.0 tables
and confirm with golden strings that contain recent additions.

**OPEN (pathological input):**
- tiktoken's Rust `encode_ordinary` can panic on pathological backtracking, for example long whitespace runs. mistral-common turns the panic into `ValueError("Regex error while tokenizing")` (tekken.py:468-477).
- The threshold was not determined (it depends on `fancy-regex`'s backtrack limit).
- The linear scanner above never fails. Gufo must decide whether to reject such input or encode it. Encoding it is the natural choice.

### 1.4 BPE (tiktoken `byte_pair_encode`)

For each piece, take its UTF-8 bytes `b`:

1. If `b` is a whole vocab entry, emit its rank (tiktoken checks the encoder
   map before merging; `REF/reftok.py:36-39`).
2. Otherwise merge by rank. This mirrors tiktoken's `_byte_pair_merge`; there
   is no merges list, and a pair may merge iff the concatenated bytes are a
   vocab entry:

```
parts = [(0, R(b[0:2])), (1, R(b[1:3])), …, (n-2, R(b[n-2:n])), (n-1, MAX), (n, MAX)]
   // parts[k] = (start offset, rank of merging parts[k] with parts[k+1]); R(x) = rank or MAX
rank_at(k) = (k+3 < parts.size()) ? R(b[parts[k].start : parts[k+3].start]) : MAX
loop:
  find the smallest rank over parts[0 .. size-2]; ties → smallest index (strict '<' scan)
  if it is MAX: stop
  i = that index
  if i > 0: parts[i-1].rank = rank_at(i-1)      // computed BEFORE removing parts[i+1]
  parts[i].rank = rank_at(i)
  erase parts[i+1]
emit R(b[parts[k].start : parts[k+1].start]) for k = 0 .. size-2
```

- All 256 single bytes are tokens, so every piece encodes.
- IDs are `rank + 1000`.
- The O(n²) scan matches tiktoken. A heap is fine for long pieces if it keeps leftmost-on-tie order.
- Data: a hash map `bytes → rank` (261,144 entries) and a `rank → bytes` table.

Input text must be valid UTF-8.
- tiktoken's Python wrapper re-encodes a `str` that holds lone surrogates through UTF-16 `surrogatepass` → `replace`, so each lone surrogate becomes U+FFFD.
- A C++ JSON front end should map unpaired `\uD800`-style escapes to U+FFFD.
- **OPEN:** this is tiktoken behaviour from memory of its source (`tiktoken/core.py`). tiktoken is not in the workspace.

### 1.5 Encode API and special tokens in text

`Tekkenizer.encode(s, bos, eos)` returns `[BOS?] + [r + 1000 for r in encode_ordinary(s)] + [EOS?]` (tekken.py:479-496).

`encode_ordinary` never recognises special-token strings: the tiktoken
`Encoding` is built with `special_tokens={}` (tekken.py:221). User text that
contains `[INST]` or `<s>` is plain text:

| Text | IDs |
| --- | --- |
| `[INST]` | 1091, 213975, 1093 |
| `[THINK]` | 1091, 10339, 46300, 1093 |
| `<s>` | 169258, 1062 |
| `</s>` | 1853, 1115, 1062 |
| `" [/INST]"` | 108237, 213975, 1093 |

Special IDs appear only where the instruct encoder inserts them (section 3).
There is no text-level special-token parsing anywhere in the chat path.

### 1.6 Decode

`decode(ids, policy=IGNORE)` (tekken.py:591-611, `_decode_all` :498-541):

1. Split `ids` into maximal runs of "special" (`id < 1000`) and "regular" IDs
   (`itertools.groupby`).
2. Special runs:
   - IGNORE (the default) drops them, `[THINK]` included;
   - KEEP emits each `token_str`;
   - RAISE throws.
   - A negative ID throws.
3. Each regular run is decoded on its own: concatenate the token bytes and
   decode as UTF-8 with `errors="replace"` (tiktoken `Encoding.decode`'s
   default). An ID ≥ 262144 throws.
4. Join the pieces.

Consequence: a multi-byte character split across a special token is
replaced in both halves. This holds even under IGNORE, because the run boundary
is still there.

Python's `replace` substitutes one U+FFFD per *maximal subpart* of an
ill-formed sequence. This is the Unicode/WHATWG recommendation, checked in
CPython 3.14:

| Bytes | Result |
| --- | --- |
| `E6 97 41` | `U+FFFD A` (truncated 3-byte sequence = 1 replacement) |
| `FF FE 41` | `U+FFFD U+FFFD A` |
| `ED A0 80 41` | 3 × U+FFFD, `A` (surrogate: ED A0 is invalid at the second byte) |
| `F0 9F 98 41` | `U+FFFD A` |
| `C0 AF 41` | 2 × U+FFFD, `A` (overlong lead byte C0 is never valid) |
| `F4 90 80 80 41` | 4 × U+FFFD, `A` (above U+10FFFF) |
| `E6 97` (end) | `U+FFFD` |

`id_to_piece(id)` decodes a single token the same way (tekken.py:612-631).
`id_to_byte_piece(id, policy)` returns the raw bytes (tekken.py:633-666).

**Streaming decode (Gufo):**
- Keep a byte buffer per output channel.
- Emit the longest prefix that is complete UTF-8.
- Hold back a trailing sequence that is still a valid *prefix* of a character (at most 3 bytes).
- Emit U+FFFD per maximal subpart as soon as a sequence is definitely invalid.
- Flush the held bytes as U+FFFD at the end of the stream or at a channel switch (a special token).

This gives the same text as decoding the whole run at once. vLLM does the
equivalent with byte pieces when a piece contains U+FFFD
(vllm_tokenizers_mistral.py:552-562).

---

## 2. Version and encoder class

- `TJ` `config.version` is `"v15"`. `Tekkenizer.from_file` accepts it:
  - the version must be a `TokenizerVersion` (tekken.py:286-294);
  - versions after v7 require `special_tokens` in the file (:296-303);
  - `model_settings_builder` is allowed only for versions that support model settings, v15 and later (:327-334; base.py:216-223).
- `MistralTokenizer.from_file` picks Tekken by file name ("tekken" in the name, `.json`). It maps v15 to `InstructTokenizerV15` (MC/tokens/tokenizers/mistral.py:312, :375-380), with:
  - `InstructRequestNormalizerV15` (normalize.py:610-688);
  - `MistralRequestValidatorV15` (validator.py:765-777).
- The vLLM wrapper requires `ValidationMode.test` (vllm_tokenizers_mistral.py:242, :258-264).
- The class chain is `InstructTokenizerV15 → V13 → V11 → V7 → V3 → V2 → V1 → InstructTokenizerBase`.
- What v15 inherits:
  - V7: `[SYSTEM_PROMPT]` blocks in place, no system prompt merged into a user turn;
  - V13: tools and settings at the *first* user turn (instruct.py:1405); `[THINK]`/`[/THINK]` (:1414-1423); tool calls without IDs (:1425-1438); tool results without ID or name (:1440-1465).
- What v15 adds: `[MODEL_SETTINGS]` (:1496-1539), and it rejects think chunks in system messages (:1541-1546).

---

## 3. v15 chat encoding

### 3.1 Pipeline

```
OpenAI request
  → ChatCompletionRequest.from_openai(messages, tools, continue_final_message, reasoning_effort, response_format, …)
       (request.py:380-468; messages.py:386-454; tool_calls.py:79-86)
  → InstructRequestNormalizerV15.from_chat_completion_request   (mistral.py:436; normalize.py:672-688)
       merges messages, sorts tool results, builds ModelSettings (defaults applied)
  → MistralRequestValidatorV15.validate_request                 (mistral.py:437)
  → InstructTokenizerV15.encode_instruct                        (mistral.py:442; instruct.py:193-276)
```

- vLLM:
  - passes the raw OpenAI messages to transformers' `MistralCommonTokenizer.apply_chat_template` (vllm_tokenizers_mistral.py:407-441);
  - that calls `ChatCompletionRequest.from_openai(...)` and then `encode_chat_completion` (transformers `tokenization_mistral_common.py:1110-1200`);
  - `reasoning_effort` and `response_format` reach `from_openai` as keyword arguments (VLLM/vllm_renderers_mistral.py:61-70);
  - `response_format` is forwarded only for `json_object` or a `json_schema` that carries a schema.

### 3.2 Token layout

`encode_instruct` emits `[BOS]` and then each normalised message in order
(instruct.py:193-276):

```
<s>
for each message m (after normalisation), in order:
  system    → [SYSTEM_PROMPT] content [/SYSTEM_PROMPT]                         (V7, instruct.py:1004-1020)
  user      → (if m is the FIRST user message:                                 (V2, instruct.py:518-577)
                  [AVAILABLE_TOOLS] json(tools) [/AVAILABLE_TOOLS]   — only if tools non-empty
                  [MODEL_SETTINGS] json(settings) [/MODEL_SETTINGS]  — only if settings ≠ none)
              [INST] content [/INST]
  assistant → content                                                          (V7, instruct.py:1265-1294)
              ([TOOL_CALLS] name [ARGS] json(arguments))*                       (V13, :1425-1438)
              </s>                     — omitted iff prefix=True (continue_final_message)
  tool      → [TOOL_RESULTS] content [/TOOL_RESULTS]                           (V13, :1440-1465)
```

- **Nothing is appended for generation.** The prompt ends with `[/INST]`, or with `[/TOOL_RESULTS]` after a tool round. The model starts its turn right away, normally with `[THINK]`.
- A turn ends with `</s>` (ID 2), the stop token.
- `add_generation_prompt` has no effect.
- The tools and settings blocks are placed on the first user message (`UserMessagePosition.first`, instruct.py:1405, :542-563). They therefore follow any leading system messages and precede the first `[INST]`.
- System messages later in the conversation are encoded where they stand (example i).
- A conversation without a user message (only system messages) emits no tools and no settings at all.
- "content" means:
  - a string, encoded as text;
  - or a list of chunks encoded in order (instruct.py:854-871): text → text; think → `[THINK] text [/THINK]` (no closing token if `closed=false`; :1467-1481); image → image tokens (3.6).
  - Before encoding, the image-first rule applies (3.5, N5).
- Text is always encoded with `encode(text, bos=False, eos=False)`. No stripping and no added separators happen anywhere, except:
  - prefix assistant string content gets `rstrip(" ")`;
  - the `"\n\n"` joins of the normaliser (section 5).

### 3.3 Model settings block (v15)

`_encode_settings` (instruct.py:1520-1539):
1. Validate against the builder.
2. Return `[]` if `settings == ModelSettings.none()`.
3. Otherwise take `model_dump(exclude_none=True)`, sort the **top-level keys only**, and write `json.dumps(ensure_ascii=False)` between ID 36 and ID 37.

Settings are built by `ModelSettingsBuilder.build_settings`
(model_settings_builder.py:284-307) from the request fields
`reasoning_effort` and `response_format` (:264-267):

- `reasoning_effort`:
  - Unset (`None`) → the builder default `"high"` (TJ; `_build_from_optional` :81-96).
  - A set value must be one of `low`, `high`, `max` (`EnumBuilder._validate_built_value` :168-178). Anything else is rejected, even though the request enum also has `none`, `minimal`, `medium` and `xhigh` (request.py:69-91): `InvalidRequestException("reasoning_effort should be one of …")`.
  - **The block is therefore always present**, unless the conversation has no user message.
- `json_schema` (`ResponseFormat.get_schema(model_settings)`, request.py:186-203):
  - `text` (default) → absent;
  - `json_object` → `{"anyOf": [{"type": "object"}, {"type": "array"}]}` (request.py:26);
  - `json_schema` → the client's `schema` **as given, whatever `strict` says**.
  - It must be a valid Draft-7 schema (model_settings_builder.py:205-246).
  - Its inner key order is kept. `exclude_none` does not reach into the dict: pydantic 2.13.4 keeps nested `null`s (checked in the workspace venv).
- The sorted top-level keys give `{"json_schema": …, "reasoning_effort": "…"}`.

Settings blocks (tokens 36 … 37):

| Effort | IDs |
| --- | --- |
| low | 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, **2358**, 23665, 37 |
| high | 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, **34037**, 23665, 37 |
| max | 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, **5332**, 23665, 37 |

Text: `{"reasoning_effort": "high"}`. Pieces: `{"`, `reason`, `ing`, `_e`, `ff`,
`ort`, `":`, ` "`, `high`, `"}`.

### 3.4 Tool definitions

The JSON is `json.dumps([tool.model_dump(exclude={"function": {"strict": True}}) for tool in tools], ensure_ascii=False)` (instruct.py:551-560).

The field order is fixed by the pydantic models:
`{"type": "function", "function": {"name": …, "description": …, "parameters": …}}`.
- A missing or `null` description becomes `""`; missing or `null` parameters become `{}`; `strict` is dropped (tool_calls.py:60-62, :79-86).
- The `parameters` dict keeps the client's key order and values. Python float re-serialisation applies (3.7).
- `tool_choice` and `parallel_tool_calls` do not change the prompt tokens. They only shape the vLLM grammar (section 4.4).
- Tools are emitted once, at the first user message, even when the tool round happens later. History that holds tool calls is valid without `tools` in the request; the README's follow-up call does exactly that (README:366-385).

### 3.5 Messages, chunk by chunk

- **System:**
  - content chunks may be text (or audio); ThinkChunk is rejected (validator.py:765-777; instruct.py:1541-1546).
  - String content is wrapped as one text chunk.
  - Consecutive system messages stay **separate** blocks (normalize.py:512-523).
- **User:**
  - string or chunks (text, image).
  - No system-prompt merging: `system_prompt` is `None` from V7 on (instruct.py:1022-1046; normalize.py:681-688).
- **Assistant:**
  - empty content and no tool calls → error (instruct.py:1274-1275);
  - string content → text; list content → think and text chunks (images rejected, :1282-1286);
  - then the tool calls; then `</s>` unless prefix.
  - OpenAI `reasoning` / `reasoning_content` becomes a leading closed ThinkChunk (messages.py:386-454, details in N9).
- **Tool call:**
  - `[TOOL_CALLS]` + encode(name) + `[ARGS]` + encode(json.dumps(json.loads(arguments), ensure_ascii=False)) (instruct.py:1425-1438, :578-582, :629-632);
  - the call ID is asserted non-empty and ≠ `"null"`, but it is **not encoded**;
  - parallel calls are concatenated: `[TOOL_CALLS]a[ARGS]{…}[TOOL_CALLS]b[ARGS]{…}`.
- **Tool result:**
  - `[TOOL_RESULTS]` + content + `[/TOOL_RESULTS]`, with no ID and no name (instruct.py:1440-1465);
  - string content is taken verbatim (no JSON normalisation in v15, normalize.py:625-635);
  - list content may hold text and images, with the image-first rule.
  - Each result is its own block, in call order (N8).

### 3.6 Images

Token grid (image.py:278-292, :313-314):

```
ratio = max(h/1540, w/1540)                       // double
if ratio > 1: w = max(round(w/ratio), 1); h = max(round(h/ratio), 1)   // Python round = half-to-even
wt = (w-1)/28 + 1; ht = (h-1)/28 + 1              // integer division; 28 = patch 14 × merge 2
tokens = ([IMG]×wt + [IMG_BREAK]) × ht, then the LAST token is replaced by [IMG_END]
count = ht·(wt+1)
```

| Size w×h | wt, ht | Tokens |
| --- | --- | --- |
| 1024×768 | 37, 28 | 1064 |
| 3000×2000 | 55, 37 | 2072 |
| 1540×1540 | 55, 55 | 3080 |
| 4000×10 | 55, 1 | 56 |
| 28×28 | 1, 1 | 2 (`[IMG][IMG_END]`) |
| 29×1 | 2, 1 | 3 |

The pixels go to the encoder resized to `(wt·28, ht·28)`:
- RGB, with RGBA composited onto white (image.py:170-185);
- `cv2.resize(float32, INTER_AREA)`;
- normalised with the CLIP mean and std (image.py:117-118, :223-243).

vision.md 3 specifies these steps exactly. This section needs only the token layout.

### 3.7 Emulating Python `json.dumps(obj, ensure_ascii=False)`

Needed for the tools, settings and tool-call arguments. The rules below were
checked in CPython 3.14:

- Separators are `", "` and `": "`, on one line, with no trailing spaces.
- `{}` and `[]` are empty.
- `true`, `false` and `null`.
- Strings are escaped as follows:
  - `"` → `\"`, `\` → `\\`;
  - `\n \r \t \b \f` → two-character escapes;
  - every other U+0000–U+001F → `\u00XX` with **lowercase** hex, e.g. `\u001b`;
  - everything else is raw UTF-8: U+007F, U+2028, U+2029, `/` and all non-ASCII stay unescaped.
- Integers are exact decimal with arbitrary precision; a 20-digit integer stays as it is.
- Floats use Python `repr`, the shortest round-trip form:
  - `1.0`, `100.0` (from `1e2`), `1.5` (from `1.50`), `0.1`, `-0.0`;
  - exponent form when the decimal exponent is < -4 or ≥ 16: `1e-07`, `1e+16` (sign always shown, at least 2 exponent digits);
  - `NaN`, `Infinity`, `-Infinity`. `json.loads` accepts these as input too.
- Objects keep insertion order: the order of first appearance in the parsed source. A duplicate key keeps its first position and takes the last value.
- Parse-side fallback: when `json.loads` fails, the raw string is kept (normalize.py:220-229, instruct.py:578-582). Failures are:
  - invalid JSON;
  - deep nesting (RecursionError);
  - an integer longer than 4300 digits (int-digit limit).

The int/float distinction must survive parsing: `1` and `1.0` serialise
differently.

### 3.8 Worked examples

Each line below is the full prompt. Token count and IDs follow.

**(a) System + user, reasoning effort high** (32 tokens)

```
<s>[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]How many primes are there below 100?[/INST]
```
```
1, 17, 8683, 1907, 1263, 30469, 23605, 1046, 18,
36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
3, 14137, 5750, 63427, 1907, 3223, 10337, 1032, 2270, 1063, 4
```
"high" may also be left unset: the builder default gives the same tokens.
Note `" 100"` → `" "`(1032) + `"100"`(2270).

**(b) Tool definition, one call, its result** (106 tokens)

Request: the README's `get_weather` tool; user `What's the weather in Paris?`;
assistant `tool_calls=[{id:"abc123XYZ", function:{name:"get_weather", arguments:"{\"city\":\"Paris\"}"}}]`
(no content); tool `{tool_call_id:"abc123XYZ", content:"Sunny in Paris, 22°C"}`.

```
<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]What's the weather in Paris?[/INST][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]Sunny in Paris, 22°C[/TOOL_RESULTS]
```
```
1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418, 1751, 1095,
45333, 1588, 1418, 8490, 1557, 1418, 4180, 1327, 4606, 29317, 1476, 1263, 11205, 11069, 1418, 27766,
1557, 6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557, 6333, 27348, 1557, 6333, 4999, 1557,
1418, 3711, 23665, 2424, 1418, 21036, 1557, 10003, 27348, 6230, 3500, 11686, 6,
36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
3, 14603, 2083, 1327, 29317, 1320, 13125, 1063, 4,
9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 65852, 23665, 2,
7, 51182, 7167, 1320, 13125, 1044, 1032, 2251, 21378, 8
```
- The client's arguments `{"city":"Paris"}` are re-serialised as `{"city": "Paris"}`.
- The call ID appears nowhere.
- The model's next turn follows `[/TOOL_RESULTS]` (ID 8) directly.

**(c) Earlier reply with reasoning, effort max** (41 tokens)

Request: user `What is 2+2?`; assistant `{content:"4", reasoning:"2+2 = 4."}`;
user `And 3+3?`; `reasoning_effort:"max"`.

```
<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]What is 2+2?[/INST][THINK]2+2 = 4.[/THINK]4</s>[INST]And 3+3?[/INST]
```
```
1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37,
3, 14603, 1460, 1032, 1050, 1043, 1050, 1063, 4,
34, 1050, 1043, 1050, 1354, 1032, 1052, 1046, 35, 1052, 2,
3, 6890, 1032, 1051, 1043, 1051, 1063, 4
```

**Is reasoning in history kept or dropped? It is kept, for every turn.**
- v15 has no rule that drops thinking from earlier turns:
  - `is_before_last_user_message` is ignored for assistant and tool messages from V3 on (V3 passes `False`, instruct.py:812; V7 :1265-1294 and V13 :1440-1465 document it as unused);
  - the normaliser keeps ThinkChunks.
- If the client sends `reasoning`, `reasoning_content` or `{"type":"thinking"}` chunks, they are encoded as `[THINK]…[/THINK]` in place.
- If the client omits them, which most OpenAI clients do, they are absent. The README's tool example also re-sends the assistant turn without reasoning (README:369-371).
- Both forms are valid input.
- For comparison, the vLLM test fixture for v13 keeps a `[THINK]` block both in history and in the system prompt (VLLM tests/renderers/test_mistral.py:150-205). v15 rejects it in the system prompt.

**(d) User text + image, image moved first** (56×56 → 2×2 grid; 24 tokens)

```
<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]Describe this.[/INST]
1, 36,…,37 (high), 3, 10, 10, 12, 10, 10, 13, 159287, 1769, 1046, 4
```
The content was `[text "Describe this.", image]`.

**(e) Parallel calls, results answered in reverse order** (effort low; 79 tokens)

Tool `{"name":"get_weather"}` (no description or parameters). Calls `A`
(Paris) and `B` (Rome). The tool messages arrive B (`"25"`) and then A (`"18"`)
and are sorted back to call order.

```
<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "", "parameters": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Paris and Rome?[/INST][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}</s>[TOOL_RESULTS]18[/TOOL_RESULTS][TOOL_RESULTS]25[/TOOL_RESULTS]
tail: …, 9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 65852, 23665,
         9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 1082, 2288, 23665, 2,
         7, 2023, 8, 7, 1964, 8
```

**(f) `continue_final_message`** (last assistant `"The answer is "`; 19 tokens)

```
<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]The answer is
… 3, 25415, 4, 2599, 5873, 1460        (trailing space stripped, no </s>)
```

**(g) `response_format: json_object`** (42 tokens)

```
<s>[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, "reasoning_effort": "high"}[/MODEL_SETTINGS][INST]List three colors as JSON.[/INST]
1, 36, 3745, 7928, 90526, 1557, 6333, 3146, 5644, 1557, 80322, 4999, 1557, 1418, 6692, 10274, 6333,
4999, 1557, 1418, 4744, 171811, 2424, 1418, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665,
37, 3, 2550, 6755, 22296, 1569, 12933, 1046, 4
```

**(h) Two system messages, two consecutive user messages `one`, `two`** (24 tokens)

```
<s>[SYSTEM_PROMPT]A[/SYSTEM_PROMPT][SYSTEM_PROMPT]B[/SYSTEM_PROMPT][MODEL_SETTINGS]{…high…}[/MODEL_SETTINGS][INST]one\n\ntwo[/INST]
1, 17, 1065, 18, 17, 1066, 18, 36,…,37, 3, 2020, 1266, 56277, 4
```

**(i) A system message after the first user turn** (28 tokens)

Messages: user `Hi`, assistant `Hello!`, user `Bye`, system `Be brief.`.

```
<s>[MODEL_SETTINGS]{…high…}[/MODEL_SETTINGS][INST]Hi[/INST]Hello!</s>[INST]Bye[/INST][SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]
… 3, 25415, 4, 21424, 1033, 2, 3, 1066, 3467, 4, 17, 5123, 24966, 1046, 18
```

A system message may follow only a user or system message, or start the
conversation. **A system message directly after an assistant or tool message
is rejected** (validator.py:422-458). OpenAI clients that inject such messages
fail.

### 3.9 Consequences for prefix caching

- The tools and settings sit early in the prompt, after the leading system messages. Changing the effort, the tools or `response_format` therefore invalidates everything after the system prompt.
- An earlier assistant turn is re-encoded from what the client sends back. The generated tokens and the re-encoded history can differ:
  - the reasoning may be missing;
  - whitespace the parser stripped is lost (4.2);
  - tool-call arguments are re-serialised;
  - IDs are absent.
- The cache must therefore compare tokens, not assume that the history matches the generated stream. The safe boundary is the end of the last `[/INST]` or `[/TOOL_RESULTS]` before the generated turn.

---

## 4. Output parsing (reasoning / content / tool calls, streaming)

### 4.1 What the model emits

Shape, as the guidance grammar describes it (MC/guidance/data/think_grammar.lark.jinja; grammar_factory.py:101):

```
body   := think? ( content | content? fcall+ )          // tool_choice auto
think  := [THINK] text [/THINK]
fcall  := [TOOL_CALLS] WS? name [ARGS] WS? json WS?     // WS = [ \t\r\n]{1,8}
end    := </s>
```

- `tool_choice=required` (or a named tool) drops the content alternative; `none` drops `fcall`.
- With `json_object` / `json_schema` and no tools, the body is `think? WS? json` (v15: `think_with_json`, grammar_factory.py:481).
- The grammar is applied only when vLLM builds it, through `adjust_request` (VLLM/vllm_parser_mistral.py:368-459). Without a grammar the shape is a model habit, not a guarantee.

### 4.2 Parser (token-ID state machine)

This follows vLLM's `mistral_config` (VLLM/vllm_parser_mistral.py:176-295). Gufo should drive it by **token ID**, never by text: `[THINK]` written as text is ordinary tokens (1.5).

States: CONTENT (initial), REASONING, TOOL_NAME, TOOL_ARGS.

| State | Token | Next | Action |
| --- | --- | --- | --- |
| CONTENT | 34 `[THINK]` | REASONING | — |
| REASONING | 34 `[THINK]` | REASONING | absorbed |
| REASONING | 35 `[/THINK]` | CONTENT | reasoning ends |
| CONTENT | 35 `[/THINK]` | CONTENT | stray, absorbed |
| CONTENT / REASONING | 9 `[TOOL_CALLS]` | TOOL_NAME | reasoning ends, call k starts |
| TOOL_NAME | 32 `[ARGS]` | TOOL_ARGS | name final |
| TOOL_NAME | text `{` | TOOL_ARGS | fallback for `name{…}`; the `{` goes into the arguments |
| TOOL_ARGS | 9 `[TOOL_CALLS]` | TOOL_NAME | call k ends, call k+1 starts |
| any | 2 `</s>` | done | close the open call |
| any | other ID < 1000 | — | drop (vLLM skips specials except 9/32/34/35) |
| any | regular ID | — | append bytes to the current channel |

Post-processing flags set in vLLM's config (`strip_trailing_reasoning_whitespace=True`, `drop_whitespace_only_content_before_tools=True`, `stream_arg_deltas=True`, `tool_args_json=True`; :290-294):

- **Reasoning:** trailing whitespace is stripped. Text before `[THINK]` is content.
  - Output that never contains `[THINK]` is all content.
  - An unclosed `[THINK]` (EOS or length cut) leaves everything after it as reasoning. This matches vLLM's Rust reasoning parser `rust/src/parser/src/reasoning/mistral.rs`.
- **Content:** content that is only whitespace before the first `[TOOL_CALLS]` is dropped (content = null).
- **Tool name:** the text between `[TOOL_CALLS]` and `[ARGS]`. The grammar allows up to 8 whitespace characters after `[TOOL_CALLS]`; strip them.
- **Arguments:** strip, then take the first complete JSON value (`raw_decode`) and drop any trailing text. Empty → `"{}"`. If it is not JSON, keep the stripped text (`_extract_args_json`, :960-975).
- **IDs:** each call gets a random 9-character `[A-Za-z0-9]` ID (`MistralToolCall`, :87-100). The model never emits IDs in v13+.
- `finish_reason` is `tool_calls` when at least one call was parsed.

Streaming deltas:
- Reasoning deltas are sent while in REASONING, content deltas while in CONTENT.
- For a tool, the name is sent when it is final (at `[ARGS]` or `{`), then the argument bytes as they arrive.
- Because the markers are single tokens, no partial-tag hold-back is needed. Hold back only:
  - incomplete UTF-8 (1.6);
  - trailing whitespace of reasoning, until a non-space character or `[/THINK]`/`[TOOL_CALLS]` decides it;
  - whitespace-only content, until a non-space character, `[TOOL_CALLS]` or EOS decides it.

**OPEN (engine details):** the shared vLLM `ParserEngine` that implements these
flags (`vllm/parser/engine/…`) was not extracted. Not confirmed:
- whether it also strips *leading* reasoning or content whitespace;
- how it treats a tool name containing whitespace;
- what `wait_for_reasoning` does exactly.

Check this against the engine source, or against vLLM responses, before
relying on byte-exact deltas.

### 4.3 Replaying a parsed turn

- To re-send a turn the way vLLM clients do, put the reasoning text into `reasoning` (or `reasoning_content`), the content into `content`, and the calls into `tool_calls` with `arguments` as a string.
- The encoder rebuilds the turn as `[THINK]r[/THINK]c[TOOL_CALLS]…</s>`, with no separators.
- Whitespace the parser stripped is gone, so the re-encoded turn can be shorter than the generated one (3.9).

### 4.4 Grammar notes (vLLM only; no effect on prompt tokens)

`tool_choice`:
- `auto` with tools → `think? (content | content? fcalls)`;
- `none` → `think? content`;
- `required`/`any` → `think? fcalls`;
- named → `required` restricted to that one name.
- `required` or a named choice without tools is an error (grammar_factory.py:127-168).

Tools:
- Strict tools constrain the `[ARGS]` JSON to their parameters schema.
- Non-strict tools accept any object.
- Calls repeat (`(…)+`) only if `parallel_tool_calls` (grammar_factory.py:255-283).

JSON response formats:
- They may be combined only with `tool_choice` `auto` or `none` (:171-200).
- A non-strict `json_schema` constrains only to "any object or array". The settings block still carries the full schema (request.py:186-203).

---

## 5. Validation and normalisation rules that change tokens

Normalisation (`InstructRequestNormalizerV15` and `from_openai`):

- **N1:** role `developer` → `system` (MC/protocol/instruct/converters.py:42-43).
- **N2:** consecutive messages with the same role are merged (normalize.py:375-419). Separators are inserted *only between texts of different messages*. A non-text chunk (image, think) flushes the text and acts as a barrier: no separator is added across it (normalize.py:34-94).
  - user + user → one user; texts joined with `"\n\n"` (normalize.py:31);
  - assistant + assistant → contents joined with `"\n\n"`, tool calls concatenated, `prefix` ORed (:319-354);
  - system messages stay separate (:512-523);
  - tool messages stay separate (:625-635).
- **N3:** within one message, adjacent text chunks are joined with `""` in v15 (normalize.py:623). A text-only result becomes a plain string.
- **N4:** empty strings and empty text chunks are dropped (normalize.py:66, :74). A user message with `""` encodes as `[INST][/INST]`.
- **N5 (image first):** if a chunk list has ≥ 2 chunks, the **last** one is an image, and all the others are text, the image moves to the front (instruct.py:842-852). This applies to user, system, assistant and tool lists (`force_img_first=True`, :233, :1016, :1282, :1458). It is applied after N3, so `[text, text, image]` becomes `[image, text]`, while `[text, image, text]` and `[image, text, image]` stay as they are.
- **N6 (tool-call arguments):**
  - `json.loads` → `json.dumps(ensure_ascii=False)` (normalize.py:220-229, :309-314); the encoder parses and dumps once more (instruct.py:578-582, :629-632, :1436);
  - `None` or `""` → `{}`;
  - a dict passed in is dumped first (tool_calls.py:231-246);
  - **invalid JSON is kept raw and then encoded as a JSON string literal**: arguments `not json` → `[ARGS]"not json"`.
- **N7:** tool-result content is verbatim. No JSON re-formatting happens in v15, unlike ≤ v13.
- **N8:** tool results are stably sorted by the position of their `tool_call_id` among the calls of the latest assistant message. IDs that are not found go last (normalize.py:592-602, :625-635).
- **N9 (reasoning):**
  - `reasoning_content` or `reasoning` (both present → they must be equal, else an error; an empty string is ignored) becomes `ThinkChunk(closed=True)`, inserted first (messages.py:386-454);
  - combining it with thinking chunks in `content` is an error;
  - a `{"type":"thinking","thinking":…,"closed":…}` chunk maps directly (chunk.py:503-573);
  - `closed=false` omits `[/THINK]`.
- **N10 (prefix):**
  - `continue_final_message=true` sets `prefix=True` on the last message, which must be an assistant message (request.py:39-49);
  - no `</s>` is added;
  - string content gets `rstrip(" ")`, spaces only (instruct.py:636-641). List content, i.e. a turn with a ThinkChunk, is **not** stripped.
- **N11 (tool definitions):** see 3.4.
- **N12 (settings):** see 3.3. The default effort is `high`; `json_schema` comes from `response_format`.
- **N13 (vLLM only):**
  - tool-call IDs and `tool_call_id`s longer than 9 characters are cut to their last 9 (vllm_tokenizers_mistral.py:89-116). This changes pairing, not tokens.
  - `chat_template` and `chat_template_kwargs` are rejected (:177-192).
  - `enable_thinking` and similar template-only keywords are dropped (:407-441).
- **N14:** lone surrogates → U+FFFD (1.4).

Validation (`MistralRequestValidatorV15`, test mode). These rules reject;
they do not rewrite:

- **V1 (conversation shape):**
  - it must be non-empty; a single message must be user or system; it must not start with a tool message (validator.py:492-522);
  - allowed successors (validator.py:422-458): system → user, assistant or system; user → user, assistant or system; assistant → user, assistant or tool; tool → tool, assistant or user;
  - the last message must be user or tool (or system), or an assistant with prefix (:460-490).
- **V2 (assistant):**
  - needs content or tool calls;
  - both together are allowed (v5+);
  - chunks may be text or thinking only (validator.py:342-389, :696-698).
- **V3 (function names):** names of tools and calls must match `^[a-zA-Z0-9_-]{1,64}$`. Tool `parameters` must be a valid Draft-7 schema (validator.py:239-257, :321-331).
- **V4 (call IDs):**
  - a tool-call ID or `tool_call_id` must be non-empty and ≠ `"null"`. There is **no** 9-alphanumeric rule in v13+; that rule (validator.py:50) applies only to v3–v11.
  - Pairing by ID:
    - a result must answer a call of the latest assistant message;
    - IDs must not repeat;
    - every call must be answered before the next assistant message.
  - Test mode does not require answers to the calls of the *final* round (validator.py:710-762).
- **V5 (system):** chunks may be text or audio only; a ThinkChunk is an error (validator.py:765-777).
- **V6 (settings):** `reasoning_effort` must be in `{low, high, max}`. A `json_schema` must be Draft-7 (3.3).
- **V7 (prefix):** an assistant with `prefix=True` must be the last message (validator.py:386-388).
- **V8 (vLLM request):** `reasoning_effort` must be a mistral-common enum value (vllm_tokenizers_mistral.py:177-192). mistral-common then narrows it to the three values in V6.

---

## 6. Golden test cases

Generate the fixtures once with mistral-common 2.0.0rc1 in a throw-away
environment. Use `MistralTokenizer.from_file(tekken.json, mode=ValidationMode.test)`,
then `encode_chat_completion(ChatCompletionRequest.from_openai(...))` for chat
cases and `instruct_tokenizer.tokenizer.encode/decode` for text cases.
Store the input JSON, the expected IDs and the decoded `KEEP` string. The values
marked † were computed here with `REF/` and are expected to match.

Text encode (`bos=eos=False`):

- T1: `""` → `[]`.
- T2: Single bytes and controls: `"\x00"`, `"\x7f"`, `"\t"` (1009), `"\n"` (1010), `"\n\n"` (1266), `" "` (1032), `"  "` (1256).
- T3: All rows of the 1.3 table † (whitespace kinds, digit grouping, camelCase, CJK, emoji, Arabic-Indic digits, NBSP, U+001C–U+001F).
- T4: Special strings as text: `"[INST]"`, `"[THINK]"`, `"<s>"`, `"</s>"`, `"[TOOL_CALLS]"`, `"<SPECIAL_500>"` †.
- T5: Whitespace runs: 1, 2, 3, 1023, 1024, 1025 and 5000 spaces, each followed by `x`; the same runs at the end of the string; mixed `" \t \n \r\n "`.
- T6: Digit runs of length 1–10, a 1000-digit number, superscript and Roman numerals, `"3.14159e-10"`.
- T7: Combining marks: `"é"`, a mark at the start of a string, after a space and after a digit; ZWJ emoji sequences; flags; skin tones.
- T8: Mixed scripts: Latin, Greek, Cyrillic, Hebrew, Arabic, Devanagari, Thai, Hangul, Japanese kana with prolonged-sound mark `ー` (Lm), Ethiopic.
- T9: Code: a Python snippet with tabs and CRLF, JSON, a URL with `/` runs (`"http://a.b/c"` †), a path `"a/b/\n"`.
- T10: Lone surrogate from a JSON escape `"\ud800x"` (expect U+FFFD handling, 1.4).
- T11: A very long single-piece word (100k letters) and 100k whitespace characters: performance, plus the Python ValueError question (OPEN).
- T12: Unicode 16/17 additions (for example U+1FADC, U+11F00 Kawi): category-table version check.

Decode:

- D1: Every ID 0..999 under IGNORE, KEEP and RAISE.
- D2: IDs that split a multi-byte character, decoded whole, token by token (`id_to_piece`), and with `[THINK]` in the middle (1.6).
- D3: IDs 262143 and 262144 (the second must fail).
- D4: The byte sequences of the 1.6 table, through tokens whose bytes form them, e.g. single-byte IDs 1000 + byte.
- D5: Round trip `decode(encode(s)) == s` for the T-cases (holds for valid UTF-8).

Chat (`encode_chat_completion`):

- C1–C9: examples (a)–(i) of 3.8 †.
- C10: Effort unset, `low`, `high`, `max`; `medium`, `none` and `xhigh` must fail.
- C11: `response_format`: `text`; `json_object`; `json_schema` with a strict and a non-strict schema whose keys are in non-alphabetical order, with a nested `null`, a float `1.0`, `1e2` and a non-ASCII `description`.
- C12: Tools: two tools; `description` missing and `null`; `parameters` missing; `strict: true`; non-ASCII and control characters (`\u001b`) in descriptions; nested schema key order.
- C13: Tool-call arguments as compact JSON, pretty-printed JSON, `""`, `null`, invalid JSON (`not json`), a JSON array, a number, non-ASCII, `1.50`, a large integer, a duplicate key.
- C14: Parallel calls with results out of order (e); three calls; results interleaved with nothing else.
- C15: Tool result as a text-chunk list (`["a","b"]` → `ab`), as `[text, image]` (image first), and as a JSON string (verbatim).
- C16: Assistant history:
  - `reasoning` only;
  - `reasoning_content` only;
  - both equal;
  - both different (error);
  - thinking chunks plus `reasoning` (error);
  - `closed:false`;
  - reasoning together with tool calls and no content;
  - empty content with tool calls.
- C17: `continue_final_message`: a string with trailing spaces and tabs (only the spaces go); a list content with a think chunk (no strip); a prefix that is not last (error).
- C18: Merging:
  - user+user as strings;
  - user `[text]` + user `[text]`;
  - user `[text, image]` + user `[text]` (no `\n\n` across the image);
  - user `[text, text]` within one message (`""`);
  - assistant+assistant with tool calls in both.
- C19: System placement:
  - leading;
  - two leading;
  - mid-conversation;
  - final message;
  - system only (no `[INST]`, no settings);
  - `developer` role;
  - a system message with a think chunk (error).
- C20: Images: the sizes of the 3.6 table, an RGBA PNG, `[image, text]`, `[text, image]`, `[text, image, text]`, `[image, image, text]`, two images in different turns.
- C21: Edge structures:
  - an assistant first message followed by a user message: accepted by the rules read here, since from V7 on no empty user message is inserted (normalize.py:413-416, :468), giving `<s>…</s>[MODEL_SETTINGS]…[INST]…`; confirm;
  - tool first (error);
  - a call without a result followed by a user message: accepted in test mode when no later assistant message follows, because the count check runs only at the next assistant message (validator.py:710-754), so the call is encoded without a result; confirm;
  - a system message after an assistant or tool message (error);
  - a duplicate call ID (error);
  - call IDs `"null"` and `""` (error);
  - a 40-character call ID (vLLM truncation).
- C22: Text that contains `[THINK]`, `[TOOL_CALLS]`, `</s>` inside user content and tool results (plain tokens).

Output parsing (feed token IDs; expect reasoning / content / calls):

- P1: `[THINK]r[/THINK]c</s>`.
- P2: `c</s>` (no think).
- P3: `[THINK]r` cut by the length limit.
- P4: `[THINK]r[/THINK]\n\n[TOOL_CALLS]f[ARGS]{"a": 1}</s>` (whitespace-only content dropped).
- P5: Two calls.
- P6: `[TOOL_CALLS]f{"a":1}` (no `[ARGS]`).
- P7: Arguments followed by trailing text.
- P8: Empty arguments.
- P9: Invalid JSON arguments.
- P10: `[TOOL_CALLS]` directly after `[THINK]r` (reasoning implicitly closed).
- P11: A stray `[/THINK]` in content.
- P12: A duplicate `[THINK]`.
- P13: Multi-byte characters split across tokens in reasoning, content and arguments (streaming hold-back).
- P14: `[THINK]` as text tokens in content (must stay content).

---

## 7. OPEN points (summary)

1. ~~IDs not confirmed by mistral-common.~~ Settled: the section 6 fixtures, written with mistral-common 2.0.0rc1, reproduce every example.
2. **Unicode version** of tiktoken's `fancy-regex` category tables. Not checked; affects only newly assigned code points. Use Unicode 16.0 and test T12.
3. **Pathological input.** The input size at which tiktoken panics and mistral-common raises `ValueError` was not determined. The C++ scanner has no such limit.
4. **tiktoken details from memory.** tiktoken is not in the workspace, so these are unverified here:
   - lone-surrogate handling (UTF-16 `surrogatepass` → `replace`);
   - `decode(errors="replace")` as the default;
   - the "whole piece in vocab first" shortcut. The shortcut does not change results, because a whole-piece token is also what merging would reach when it exists.
5. **Low effort.** Whether `low` makes the model emit an empty `[THINK][/THINK]`, a short think block, or none. The grammar allows all three; the README says nothing. Needs a model run.
6. **Whitespace around `[/THINK]` and tool markers.** What the model emits there, and exactly what vLLM's shared `ParserEngine` strips: leading whitespace, the name, and the semantics of `wait_for_reasoning`. The engine source was not extracted.
7. **vLLM's `response_format` and `structured_outputs` interplay.** `structured_outputs.json` maps to a strict `json_schema` named `response` (VLLM/vllm_parser_mistral.py:103-135). The renderer forwards `response_format` to mistral-common for the prompt (vllm_renderers_mistral.py:61-70) independently. Whether both paths always yield the same settings block when a client sets `structured_outputs` without `response_format` was not traced; the prompt would then lack `json_schema`.
8. **pydantic version.** The rule "nested `null` kept in `json_schema`" was checked with pydantic 2.13.4. The pydantic version vLLM's environment pins was not checked.

---

## 8. This extension's implementation

| Part | Code | Checked by |
| --- | --- | --- |
| Tekken encode/decode (sections 1.3–1.6) | `tekken.cpp` (ICU 78 for the Unicode categories) | `mistral5.pretokenizer`, `mistral5.tokenizer` against `tests/fixtures/tekken_golden.json` (`tools/reference/tekken_golden.py`, 78 encode and 11 decode cases) |
| Python `json.loads`/`json.dumps` (3.7) | `python_json.cpp` | `mistral5.python_json` |
| v15 normalisation, validation and encoding (sections 3, 5) | `chat_template.cpp` | `mistral5.chat_template` against `tests/fixtures/chat_golden.json` (`tools/reference/chat_golden.py`, 55 prompts and 10 rejections) |
| Image token grid (3.6) | `ImageTokenGrid`, `ImagePlaceholders` | `mistral5.python_json` (the 3.6 table) and the image prompts of the chat fixture |

The encoder takes Gufo's `ext::ChatRequest`, not the OpenAI body, so some of
section 5 is decided before it runs:

- Gufo's chat decoder rejects tool-call arguments that are not a JSON object
  (N6's `""`, `null`, arrays, numbers, invalid JSON) and any JSON with a
  repeated object key; mistral-common would encode them. The encoder still
  implements Python's rules for whatever reaches it.
- Tool parameters arrive with numbers spelled from their value: `1.0` and
  `1e2` in a tool schema become `1` and `100` where Python writes `1.0` and
  `100.0`, and integers beyond 2^53 lose digits. Tool-call arguments keep the
  client's spelling, so N6 holds for them. A strict tool without parameters
  arrives with Gufo's closed empty schema, where mistral-common writes `{}`.
- Reasoning in history comes from `reasoning_content`, `{"type": "thinking"}`
  parts and Responses reasoning items; an assistant message's `reasoning`
  field (N9) is not read. A thought is always closed (`closed: false` cannot
  be sent).
- `response_format` reaches runners as a compiled constraint plus an
  instruction that Gufo appends to the first system message
  (`framing_suffix`), not as the schema. The `json_schema` setting is
  therefore not written for Gufo requests yet; `ChatEncodeOptions::json_schema`
  is ready for it.
- Reasoning effort: Gufo's levels map to v15's (`SelectReasoningEffort`):
  minimal and low → `low`, medium and high → `high`, xhigh and max → `max`.
  Disabled reasoning maps to `low`, since v15 has no "off".
- An assistant message with neither content nor tool calls is accepted and
  encoded as an empty reply (`</s>`), where mistral-common rejects it
  ("must have either content or tool_calls, but not none"). Gufo's clients
  send one when a stop sequence cut a reply before its text.
- Draft-7 validation of tool schemas (V3) is not repeated.
- `continue_final_message` (N10) is implemented but Gufo has no request field
  for it; a final assistant message is rejected as in the reference.

Output parsing (section 4) is Gufo's: it parses replies as text, finds
reasoning by `ReasoningDelimiters` (`[THINK]`, `[/THINK]`) and calls through
the tool dialect `mistral-v15` (`tool_calls.cpp`, checked by
`mistral5.tool_calls`). Two Gufo rules shape the spelling:

- Every dialect marker must contain `<` (`RegisterToolDialect`), which
  `[TOOL_CALLS]` does not. The runner therefore publishes that token as
  `<[TOOL_CALLS]>`; every other special token publishes its name.
  `ScanMistralToolCalls` reads `<[TOOL_CALLS]>NAME[ARGS]{...}` per call.
  Ordinary text that spells a marker is not a special token and stays content.
- A tool grammar must close every call with a nonempty literal
  (`JsonConstraint::WithTools`), and a stop token cannot supply it, because
  constraints ignore the text of stop pieces. A v15 call ends where the next
  `[TOOL_CALLS]` or `</s>` begins. In the constraint vocabulary only, both
  tokens therefore start with the byte 0x1e: `[TOOL_CALLS]` is
  `\x1e[TOOL_CALLS]` and `</s>` is `\x1e</s>`, ordinary text. The grammar
  syntax (`NativeToolSyntax`) opens with `\x1e[TOOL_CALLS]`, closes each call
  with `\x1e`, joins calls with `[TOOL_CALLS]` and ends the block with
  `</s>`. A grammar that can only stop (a finished `response_format` answer)
  gets `<pad>` as its stop token, and the runner stops at `<pad>` as at
  `</s>`. Single, required and parallel calls, streamed calls and
  `response_format` work this way. One difference remains: since `</s>` is
  text to grammars, the model can stop inside a constrained reasoning phase,
  which Gufo's stop rule would otherwise prevent. Without a grammar (no
  tools, no `response_format`) nothing changes.
