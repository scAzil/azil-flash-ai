# AZiL Flash AI

[English](README.md) · [Türkçe](README.tr.md)

AZiL explores how a single GPU can run a mixture-of-experts model whose weights exceed RAM and VRAM. The patches target **llama.cpp b13709** and the tested DeepSeek V4 Flash Q2_K_S layout on Windows x64. They change how selected weights reach the GPU. Routing, quantization and model weights stay unchanged.

## Research branch · v1.0 candidate

[Turkish research guide](README_TR.md) · [Results](BENCHMARKS.md) · [Reproduction](RESEARCH.md)

The opt-in C++ harness reuses a bounded in-memory sequence snapshot on v0.7. Repeated-prefix request pairs completed 22.01% and 27.37% sooner in two synthetic workloads, with four repetitions per arm and exact greedy outputs and logical routing. Savings came from prefill. Sustained decode speed and long-document quality require separate testing. The optional v0.8 patch, CPU observer and grouped jobs are excluded from the candidate. Neither the installed CLI nor the editor is modified.

## Expert Cache v0.7

[Anonymous A/B data](benchmarks/v07.json) · [Engine patch](patches/03-demand-cache.patch) · [Benchmark](src/benchmark_v07.cpp)

Both arms use the v0.6 reader with 3 MiB chunks, eight workers and 16 staging slots. For each 2.625 MiB expert slice requested after a GPU miss, v0.7 estimates reuse from past demand and adds three points for membership in the calibration profile. When full, the host cache admits a slice only if it outranks the lowest-scoring resident. The oldest access breaks ties among possible victims. Outstanding GPU copies finish before a slot is overwritten.

Prediction controls retention. Both versions read on demand and issue zero speculative expert requests, so there is no additional prefetch reduction to claim. GPU priority bonuses are off in both arms. The new policy is experimental and opt-in.

One load served an A–B–B–A comparison with two new prompts and 384 decode steps. A is static v0.6 and B is dynamic v0.7. Direct reads fell from 100099.12 to 96295.50 MiB per arm at 6,804 MiB of allocated expert RAM. Pooled decode rates were 1.523 and 1.552 tokens/s. Mean arm times were 91.292 and 89.096 s. All sampled token IDs and ordered expert selections matched. Physical device reads were unavailable. Two repeats cannot establish a sustained speedup.

The reverse B–A–A–B run used the same prompts with 96 steps each, for 768 steps. Mean direct reads fell from 167,832 to 162,130.5 MiB and expert RAM from 7,056 to 6,804 MiB. Pooled decode rates were 1.466 and 1.526 tokens/s. Both runs matched token IDs and ordered expert selections across arms. Each run has only two repetitions per method.

## Earlier versions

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

## v0.7 experiment

Apply patches 01 and 02 above first, then 03 below. Patch 03 bundles the changes from v0.4 through v0.7. Use a fresh test directory in a developer PowerShell session.

~~~powershell
git -C ../llama.cpp apply --check "$patches/03-demand-cache.patch"
git -C ../llama.cpp apply "$patches/03-demand-cache.patch"
New-Item -ItemType Directory scratch07
Push-Location scratch07
cl /EHsc /std:c++17 ../tests/cache_v07.cpp
.\cache_v07.exe
cl /EHsc /std:c++17 /I..\..\llama.cpp\src ../tests/read_policy.cpp
.\read_policy.exe
Pop-Location
~~~

Build separate Windows x64 CUDA shared libraries with /DAZIL_TIMING in the engine C++ flags to export az_snapshot. Link src/benchmark_v07.cpp as ab07.exe with the same libraries as the earlier harness. Reuse the profile and environment variables from the example above. Run in a fresh local directory with matching DLLs and your own model. Keep traces and token IDs private.

~~~powershell
New-Item -ItemType Directory ../local/short07, ../local/long07
Push-Location ../local/short07
cmd /d /c "..\ab07.exe ..\model.gguf 5775 > events.txt 2> engine.log"
Pop-Location
Push-Location ../local/long07
cmd /d /c "..\ab07.exe ..\model.gguf 7557 long > events.txt 2> engine.log"
Pop-Location
python tools/check_ab.py ../llama.cpp ../local/short07 5775
python tools/check_ab.py ../llama.cpp ../local/long07 7557
~~~

5 selects static v0.6 and 7 selects dynamic v0.7. Both use AZIL_PACKED=1, AZIL_READ_POLICY=5 and AZIL_DISK_BONUS=0. The harness sets AZIL_DYNAMIC=1 only for 7. Verify the AZ07 demand only line. This experiment requires one GPU, 43 layers, 256 experts, 796 GPU slots and a valid 1,024-expert profile. The initial budget check requires 8,064 MiB. Dynamic allocation stops at 27 slabs of 252 MiB. The static arm can allocate up to 32 slabs.

Run python tools/admission.py ../llama.cpp ../local/profile.txt ../local/a.trace for a local simulation. Each row lists capacity, profile bonus, threshold and a vector of reads, replacements, resident experts and reused admissions. The simulator treats experts as units. The engine processes batches of slices, so small differences are expected.

Use fresh working directories for the two runs. Each run loads the model once. Keep logs private. The checker compares local traces and prints aggregate metrics only. The admission script also counts previous-layer-visit candidates and matches on the next visit. The engine does not submit speculative reads.

## License

Original AZiL contributions are distributed under the [MIT License](LICENSE). Portions of the patches and tests come from llama.cpp and retain the [original MIT notice](LICENSES/llama.cpp-MIT.txt). Model weights and external dependencies are governed by their own licenses. See [NOTICE.md](NOTICE.md) for attribution and scope.
