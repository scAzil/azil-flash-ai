# Attribution and scope

The engine patches and the mock cache tests contain portions of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009), copyright (c) 2023-2026 The ggml authors. The [upstream MIT notice](LICENSES/llama.cpp-MIT.txt) accompanies those portions.

AZiL changes cover layer ordering, a host memory cap, profile-based expert placement, lazy packed host buffers, read scheduling, instrumentation and demand-based slice retention. Original AZiL contributions are copyright (c) 2026 scAzil and are distributed under the [MIT License](LICENSE).

The benchmark uses separately installed llama.cpp and the Windows SDK. Model weights, CUDA binaries and third-party runtimes are not distributed in this repository.

## Research branch

The cross-layer, storage and batching probes are independently written experiments informed by the references in [RESEARCH.md](RESEARCH.md). The [EXPERT-STREAM license](https://github.com/Heman10x-NGU/expert-stream/blob/main/LICENSE) and the [neutronstar repository](https://github.com/giannisanni/neutronstar) describe MIT terms. No source from either project is bundled. The linked papers are references only. The llama.cpp MIT notice also covers the upstream context in patch 04. The local trace reader and GGUF metadata reader are invoked from a separate upstream checkout. Python psutil is a runtime dependency under BSD-3-Clause and is not redistributed.
