# AZiL Flash AI

[English](README.md) · [Türkçe](README.tr.md)

AZiL explores how a single GPU can run a mixture-of-experts model whose weights exceed RAM and VRAM. The patches target **llama.cpp b13709** and the tested DeepSeek V4 Flash Q2_K_S layout on Windows x64. They change how selected weights reach the GPU. Routing, quantization and model weights stay unchanged.

## What changed

- **v0.2** selects 1,024 experts by how many training traces needed each expert after a GPU cache miss. It pins adjacent mapped weights in runs.
- **v0.3** copies those experts into 252 MiB host buffers on first use. Allocation stops at 32 buffers. A slice becomes reusable only after a complete read.

## Measured trade-offs

[Anonymous measurements](benchmarks/summary.json) come from one RTX 4060 Ti 16 GB system with 32 GB RAM and NVMe storage. The tests cover runtime and memory use. Model quality was outside their scope.

| Mean per arm unless stated | v0.2 | v0.3 |
| --- | ---: | ---: |
| Expert RAM allocated, MiB | 8,064 | 5,796 |
| Context creation, s | 0.547 | 0.288 |
| First token including context, s | 13.43 | 15.27 |
| Direct reads, MiB | 96,351 | 102,131 |
| Throughput from median 16-step time, tokens/s | 1.244 | 1.259 |

One model load served four fresh contexts in B–A–A–B order. Each context ran two synthetic prompts with 16 and 96 decode steps after first sampling. The harness clears text history between prompts and trims only its own working set before each arm. All sampled token IDs and ordered routing records matched. Two unusually slow blocks in A skewed pooled rates. **v0.3 saved RAM but increased time to first token.** A consistent speedup remains unproven. Physical drive counts include other processes.

The separate v0.2 comparison used four short launches per arm against default tensor order. Its read and wall values are totals. Direct reads dropped 26.8%, while total wall time rose 20.3%. Do not compare those totals with the single-load means.

## Apply and test

Use an isolated, clean [llama.cpp checkout](https://github.com/ggml-org/llama.cpp/tree/4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009) at commit `4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009` in a sibling folder named llama.cpp. Run these commands from the AZiL root in a VS 2022 x64 Developer PowerShell with Python 3.11. Apply patch 01 before 02. Patch 02 retains both modes.

~~~powershell
$patches=(Resolve-Path ./patches).Path
git -C ../llama.cpp apply --check "$patches/01-expert-cache.patch"
git -C ../llama.cpp apply "$patches/01-expert-cache.patch"
git -C ../llama.cpp apply --check "$patches/02-packed-cache.patch"
git -C ../llama.cpp apply "$patches/02-packed-cache.patch"
python -B -m unittest discover -s tests -v
New-Item -ItemType Directory -Force scratch
Push-Location scratch
cl /EHsc /std:c++17 ../tests/cache.cpp
.\cache.exe
Pop-Location
~~~

Use a fresh scratch directory for the mock test. It writes synthetic.txt and invalid.txt. The tests require no model. Build the patched upstream shared libraries with CUDA support. Link src/benchmark.cpp with llama, ggml, ggml-base and Psapi using the matching headers. Keep matching runtime DLLs beside the executable.

## Local experiment

Use your own compatible MCT1 calibration traces. The generator loads the trusted upstream replay script and expects 43 layers, 256 experts per layer, six selected per token and 796 GPU slots. It ranks distinct-trace coverage and breaks ties by expert ID. The output must be a new file. The example assumes local inputs outside the repository and a fresh working directory. It can read hundreds of GiB.

~~~powershell
python tools/make_profile.py ../llama.cpp ../local/profile.txt ../local/a.trace ../local/b.trace
$env:AZIL_EXPERT_PROFILE=(Resolve-Path ../local/profile.txt).Path
$env:AZIL_MOE_PIN_MAX_MIB='8064'
$env:LLAMA_MOE_CACHE_DIRECT_IO='1'
$env:LLAMA_MOE_CACHE_WARMUP='0'
Push-Location ../local
.\ab.exe .\model.gguf BAAB
Pop-Location
~~~

Use a dedicated shell. The harness sets AZIL_PACKED to 0 for A and 1 for B. It writes local routing traces and prints token IDs. Keep these files private. The original calibration data and model are excluded.

## License

Original AZiL contributions are distributed under the [MIT License](LICENSE). Portions of the patches and tests come from llama.cpp and retain the [original MIT notice](LICENSES/llama.cpp-MIT.txt). Model weights and external dependencies are governed by their own licenses. See [NOTICE.md](NOTICE.md) for attribution and scope.
