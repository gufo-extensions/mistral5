# llama.cpp comparison

`llama_kl.cpp` runs llama.cpp teacher-forced over the texts of a
`mistral5_weights_probe --save` file and prints the line
`mistral5_weights_probe --compare` prints: how often both pick the same most
likely token, the KL divergence of the saved distribution (its 32 most likely
tokens and the rest as one outcome, a lower bound) to llama.cpp's, and both
perplexities. With `--save` it writes llama.cpp's own rows in the same format,
so `mistral5_weights_probe --compare` can measure the other direction.

It builds against a llama.cpp checkout and its shared libraries, not against
Gufo (`llama_batch_init` is deprecated in recent releases but still works):

```sh
L=/path/to/llama.cpp   # a checkout with its build in build/bin
g++ -std=c++20 -O2 -Wno-deprecated-declarations -I$L/include -I$L/ggml/include \
  tools/llama_parity/llama_kl.cpp -L$L/build/bin -lllama -Wl,-rpath,$L/build/bin \
  -o "$OUT/llama_kl"

# The reference: the checkpoint's BF16 weights, then llama.cpp on a GGUF.
mistral5_weights_probe "$M" --weights bf16 --save bf16.bin docs.md main.cpp test_runner.py gpl3.txt
"$OUT/llama_kl" MODEL.gguf --compare bf16.bin
# --cpu runs llama.cpp's CPU backend only.
```

Name the llama.cpp release (build number and commit) next to every result.
