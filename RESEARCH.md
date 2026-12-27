# Experiment protocol

This branch is a Windows x64 research harness. Keep it separate from the installed runtime. All prompts in the harness are synthetic. No model, weights, traces, snapshots, personal text, device paths or logs belong in a commit. Run Python without -O.

## Setup

Start with b13709 and the dependencies described in README.md. Use a private sibling Lab10 directory for all executables, generated ranges and observations. The runner expects sibling engine-b13709, Expert_v06/bin, Expert_v07/bin and a 1024-entry Expert_v07/profile.txt produced on calibration traces. The profile and the two version-specific DLL sets are local prerequisites. Use a clean executable folder without stray DLLs. Check the disk index using Get-Partition on the model drive before configuring the counter. A missing counter invalidates the physical comparison.

Build each of reference.cpp, prefix.cpp and probes.cpp in a VS 2022 x64 build shell with /O2 /MD /EHsc /std:c++17 /wd4996, llama.cpp include and ggml/include, psapi.lib, llama.lib, ggml.lib and ggml-base.lib. Output ref.exe, prefix.exe and probes.exe respectively. Build tests/prefix.cpp with the same headers and assertions on. Compile read_probe.cpp separately as read.exe with /O2 /EHsc /std:c++17. Run tests/test_tier.py and the prefix test before inference.

From Lab10 use a trusted local model path in MODEL and the b13709 source root in SRC. EX points to this checkout. Each run needs a fresh output directory. Allow approximately 20 minutes for the reference on the test machine, several minutes per follow-up and a hard 600 second timeout per process. Avoid concurrent GPU or storage jobs.

~~~powershell
python "$EX/tools/run_lab.py" "$EX/benchmarks/design.json" $MODEL series
python "$EX/tools/aggregate.py" series
python "$EX/tools/tier.py" "$SRC/scripts/moe-cache-tune.py" ../Expert_v07/profile.txt $CALIBRATION $HELD_OUT
python "$EX/tools/run_lab.py" "$EX/benchmarks/prefix_design.json" $MODEL prefix_runs
python "$EX/tools/check_prefix.py" prefix_runs/00-7 "$SRC/scripts/moe-cache-tune.py"
python "$EX/tools/run_lab.py" "$EX/benchmarks/probes.json" $MODEL probes
python "$EX/tools/probe_report.py" probes/00-7 "$SRC/scripts/moe-cache-tune.py"
python "$EX/tools/plan_reads.py" $SRC $MODEL_DIR series/01-6/1b6.trace ../Expert_v07/profile.txt ranges.txt
.\read.exe ranges.txt $SHARD1 $SHARD2 > reads.txt
python "$EX/tools/read_report.py" reads.txt
~~~

The replay requires the upstream gguf-py dependencies. It opens both shards with GENERIC_READ and OPEN_EXISTING, uses unbuffered, aligned overlapped I/O and checks completion lengths. It reads four windows of 1,024 slices per setting in forward, reverse, reverse, forward configuration order. This is an isolated saturation probe. The engine interleaves reads with computation, uses a different queue implementation and may achieve a different optimum.

## Measurement boundaries

- The reference order 067760760067 projects to ABBA then BAAB for every pair. Fresh processes, equal context 1024, batch 64, microbatch 8, six CPU threads, greedy, no warmup, one sequence, 796 GPU slots. The stock DLL chooses its own host pinning. The AZiL versions use an 8064 MiB ceiling. Resident allocations vary.
- The five cases include short arithmetic, fiction, code, a 35-token passage and a combined topic change. Each samples one first token and four additional steps. These small tests measure startup-sensitive workloads. They do not establish sustained long-context performance.
- Physical read bytes span ARM through WALL on the entire physical device. Sampling includes process RSS, system CPU, whole-device VRAM and GPU utilization roughly every two seconds. Model load and teardown are separate. Direct reads and submitted upload bytes come from the engine. Neither measures PCIe bus traffic. The reader wait, staging wait and enqueue counters cover CPU calls, not CUDA kernel execution. Trace collection disables the in-graph lookup fast path on this build.
- Prefix A recomputes the same explicit prefix boundary as B. B pays for the first capture and restores sequence 0 before the second suffix. A separate fresh context per arm prevents reuse across arms. Compare two logical requests, reconstructing only the omitted prefix from the first trace, and reject any other routing or greedy output change. No adapter or model changes are allowed during the snapshot lifetime. Clear or discard the slot if these settings change.
- b13709 provides llama_state_seq_save_file and llama_state_seq_load_file, including magic and version checks. The DSV4 memory backend serializes additional compression state. These checks alone do not bind an arbitrary file to the current weights, tokenizer or template. The prototype uses an exact token key in a single live context, one slot and at most 256 MiB of snapshot payload. It never deserializes an untrusted file. Persistent cross-process reuse remains disabled.
- Probes A, T, U and V compare 64/8, 32/8, 64/4 and 64/16. S and G compare two jobs in sequence and together in a two-sequence context. F instruments the same A workload with CPU shadow routing. Single exploratory trials cannot select a production setting.

## Research notes and provenance

- [Fate](https://arxiv.org/abs/2502.12224) motivates cross-layer prediction. The CPU observer reads the prior normalized FFN input and the next gate, reconstructs sqrt-softplus and selection bias and compares six predictions with six natural selections. A same-layer reconstruction acts as a sanity check. Exclude hash layers 0 through 2. The observer cannot issue speculative reads. A wrong slot is worth at most 7.875 MiB under a naive full read.
- [EXPERT-STREAM](https://github.com/Heman10x-NGU/expert-stream) motivates trace replay and an offline bound. The 864-entry model approximates complete experts. MIN permits bypass. Snapshot GPU membership every 128 misses approximates overlap. Joint ranking gives isolated reads a 25% surcharge, rewards recent use and penalizes sampled GPU duplicates. The 15% hit threshold is a workload-shift proxy. These are heuristic scores, not measured latency per expert.
- [MoE-Lightning](https://arxiv.org/abs/2411.11217) motivates the independent-job probe and separation of throughput from latency. This harness does not implement CGOPipe. Native CPU sharing chooses a fraction of misses, with no guarantee of packed RAM residency and a different slot budget. CPU sharing remains zero.
- [MoE-SpAc](https://arxiv.org/abs/2603.09983) motivates using verified speculative paths as a signal. The local DeepSeek4 MTP implementation requires one next-token block. The model reports 43 main layers without a next-token block. No draft model or speculative budget is enabled. Memory cost and gain for a separate draft remain unknown.
- [neutronstar](https://github.com/giannisanni/neutronstar) also reports a 4060 Ti 16 GB in a different CPU, DDR5, quantization and runtime setup. Its speeds are not a baseline for this experiment.

No code, model assets, paper figures or results were imported from those projects.

## Confirmatory and reader runs

Build src/prefix.cpp as both candidate.exe and reader.exe. The capped comparison requires a sibling build-azil-v01/bin/Release built from the original source with the local pin cap guard. It uses stock placement and has layer ordering disabled. Each of 0 (native), 1 (guard), 6, 7 and 9 (v0.7 plus prefix) appears four times. Arm 9 maps to Expert_v07/bin. Arms C and D compare 3 and 2 MiB in the same DLL with no prefix reuse. The engine has 16 versus 32 staging buffers in those two profiles. Window size remains 16. Do not attribute all differences to block size alone.

~~~powershell
python "$EX/tools/run_lab.py" "$EX/benchmarks/candidate_design.json" $MODEL confirm
python "$EX/tools/check_candidate.py" confirm "$SRC/scripts/moe-cache-tune.py"
python "$EX/tools/run_lab.py" "$EX/benchmarks/reader_design.json" $MODEL reader_runs
python "$EX/tools/check_prefix.py" reader_runs/00-7 "$SRC/scripts/moe-cache-tune.py" --reader
~~~
