# Attribution and scope

The engine patches and the mock cache tests contain portions of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009), copyright (c) 2023-2026 The ggml authors. The [upstream MIT notice](LICENSES/llama.cpp-MIT.txt) accompanies those portions.

AZiL changes cover layer ordering, a host memory cap, profile-based expert placement and lazy packed host buffers. No separate license is granted here for original AZiL contributions. The upstream notice applies to upstream material.

The benchmark uses separately installed llama.cpp and the Windows SDK. Model weights, CUDA binaries and third-party runtimes are not distributed in this repository.
