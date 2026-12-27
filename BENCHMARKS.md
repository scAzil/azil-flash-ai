# Expert Cache v0.8–v1.0 candidate

[Protocol and limitations](RESEARCH.md) · [Türkçe](README_TR.md)

All times below are seconds. Each main comparison has four repetitions per configuration, balanced so every pair runs ABBA then BAAB. Tables give medians with sample standard deviations where shown. Wall time covers context creation, prompts and generation. Model loading and freeing are excluded. The fixed hardware used a 5700X, 32 GB DDR4, 4060 Ti 16 GB, P3 Plus and a local V4 Flash Q2_K_S under Windows x64.

## Measured baseline

[All 12 rows](benchmarks/reference.json) · Five synthetic requests per process, 55 input tokens and 20 additional decoding steps. Exact greedy tokens and entire MCT1 traces matched. Throughput excludes the first sampled token from decode and includes first sampling in prefill.

|Engine|Prefill tok/s|Decode tok/s|Wall ± SD|Direct MiB|Device read MiB ± SD|Host cache MiB|
|---|---:|---:|---:|---:|---:|---:|
|b13709|1.010|1.173|79.31 ± 0.97|65071|77521 ± 115|12096|
|v0.6|1.213|1.234|61.96 ± 1.69|71804|71950 ± 91|5544|
|v0.7|1.278|1.283|58.90 ± 0.58|66762|66905 ± 148|6804|

Stock can show fewer direct bytes while reading more from the device. Host memory registration also touches mapped pages. Device counters include concurrent activity. Submitted uploads were 79915.5 MiB in all arms. Actual PCIe traffic and CUDA kernel time were unavailable. Do not compare these short rates directly to earlier 96-step rates.

## Simulated host policies

[Full results](benchmarks/tier.json). At 796 GPU slots and 864 RAM experts, these are estimated complete expert reads on two older traces. The two traces have previously been used for tuning. MIN uses perfect future knowledge and bypass.

|Policy|Earlier trace|Later trace|
|---|---:|---:|
|LRU|21184|22886|
|LFU with admission|20705|22472|
|Periodic decay|20532|22110|
|Profile prior|20586|22302|
|Adaptive decay|20237|22114|
|Joint cost heuristic|20401|22379|
|MIN lower bound|12991|14512|

On the later trace the joint policy duplicated about 42% of sampled RAM contents on GPU versus 37% for adaptive. It increased swaps from 3520 to 7547. It stays out of the engine. [Earlier v0.8 real runs](benchmarks/v08.json) averaged 2.15% higher decode throughput with only two repeats and about 94% more replacements. Patch 04 remains optional.

## Measured prefix experiment

[Editing, eight runs](benchmarks/prefix.json). Two 14-token requests share ten input tokens. A recomputes the prefix. B pays for its capture on the first request and restores a 12706808-byte sequence state on the second. Both use explicit prefix/suffix boundaries and the v0.7 engine.

|Metric|A|B|
|---|---:|---:|
|Wall ± SD|25.662 ± 0.217|20.013 ± 0.047|
|First request TTFT|12.335|12.293|
|Second request TTFT|8.173|2.607|
|Decode|4.819|4.841|
|Reader wait|19.903|15.399|
|Staging wait|1.686|1.234|
|Async upload submission|0.277|0.206|
|Direct MiB|28922|22418|
|Physical MiB ± SD|29006 ± 2297|22470 ± 42|

[Held-out arithmetic, 20 runs](benchmarks/candidate.json). Two different nine-token requests share six tokens. A new process per arm used the same executable. The 8064 MiB capped control is the existing instrumented b13709 build with the cap active, no layer ordering. It provides a common upper budget alongside the independent untouched stock reference. Actual allocations differ. Candidate 9 adds only prefix reuse to v0.7.

|Arm|Wall ± SD|Second TTFT|Decode|Device MiB|Host cache MiB|
|---|---:|---:|---:|---:|---:|
|0 stock|25.312 ± 0.757|8.435|3.423|20454|12096|
|1 capped control|26.709 ± 1.848|8.791|3.573|25649|8064|
|6 v0.6|19.651 ± 0.593|6.528|3.296|22679|3024|
|7 v0.7|19.650 ± 0.335|6.383|3.059|21725|6804|
|9 candidate|14.271 ± 0.246|1.161|3.056|15455|6804|

Verified exact sampled token IDs and ordered routes after accounting for the intentionally omitted prefix. Four samples per request test equivalence, not task quality. Reuse cut median paired time 22.01% and 27.37% on these two workloads. No sustained decode gain is established. There is no evidence here for 3 tok/s. Long-context reuse and real editorial workloads still need dedicated validation.

## Rejected or exploratory trials

[Single probes and per-layer quality](benchmarks/probe_results.json). Decreasing the logical batch to 32 kept output and routes but took 26.52 s versus 26.12 s. Microbatch 4 changed four output IDs. Microbatch 16 kept IDs but changed 563 token-layer expert sets. Grouping raised throughput from 0.109 to 0.152 jobs/s while first sampling took 11.06 versus 9.47 s and three output IDs changed. These trials do not qualify. Different graph partitions and floating-point evaluation order are plausible causes. They have not been isolated.

The CPU observer predicted 5849 of 8160 top-six slots across layers 3–42 (71.68% micro precision and recall). Same-layer reconstruction matched all slots. The observer took 2.046 s inside callbacks, issued no speculative reads and saved no measured time. A naive read for every wrong slot would request up to 18199.125 MiB before deduplication. Despite matching sampled tokens, 287 expert sets differed from A. The callback changes execution boundaries. These figures apply only to the observed path. Prefetch stays disabled.

## Storage decision

[Read-only replay](benchmarks/io.json) ranked 8 workers, 16 outstanding requests and 2 MiB first with 3115.48 MiB/s versus 2974.93 for 3 MiB. [Eight real engine arms](benchmarks/reader.json) reversed the ranking. With identical tokens and routing, 2 MiB took 32.539 ± 0.320 s versus 25.850 ± 0.312 s at 3 MiB. Each 2.625 MiB slice needed two pieces. Piece count doubled from 11018 to 22036, while reader wait rose from 19.335 to 27.409 s. Physical reads were approximately 28980 MiB in both cases. Engine staging counts also differ. Keep the original 3 MiB profile. No repack was performed.
