# Third-party notices

This extension contains code adapted from the projects below. Their license
texts are in [licenses/](licenses/) and are installed with the extension.

| Project | Used for | License | Revision | Source |
| --- | --- | --- | --- | --- |
| LFM3 Gufo extension | Continuation hooks, layout and adapter (`continuation_*`), through the Nemotron 3.5 extension's copy | `MIT` | `cbc13fed6deffabe39c2677abf915643137c248a` | [gufo-org/lfm3-gufo-extension](https://github.com/gufo-org/lfm3-gufo-extension) |
| Gufo (native NemoChonk support, `src/models/nemochonk_nano`) | The prefill kernels' design in `kernels/rocm/gemm.hip`: the MXFP4 scale fold into F16 weights, the byte-table decode, the pair-plane transpose and the weights-in-registers structure of `ExpertFoldKernel` (from `MoeRegWKernel`) and `DenseRegKernel` (from `GemmQ8RegWKernel`), `LdsBarrier`, and the two-read structure of the indexer's `TopKListKernel` in `kernels/rocm/kernels.hip` (from `TopKKernel`: a 12-bit histogram, then a candidate list in LDS) | `MIT` | `288e8b3e99f8fb731e13c15f934f29c69ca309e4` | [gufo-org/gufo](https://github.com/gufo-org/gufo) |

| License text | Projects |
| --- | --- |
| [licenses/lfm3-gufo-extension.txt](licenses/lfm3-gufo-extension.txt) | LFM3 Gufo extension |
| [licenses/gufo.txt](licenses/gufo.txt) | Gufo |
