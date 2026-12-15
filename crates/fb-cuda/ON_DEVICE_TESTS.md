# fb-cuda on-device test plan (Mac mini M4, Linux / Vulkan)

The 30-qubit quantum engine and the `nn` kernels were developed off-device. They were checked
there against f64 / CPU references, with Rust transliterations of every GLSL kernel run over
the exact buffers the runtime submits. Two things only the Mac mini can check:

1. that naga compiles the four new shaders (`quantum_tile.comp`, `quantum_pair.comp`, the
   `nn` kernels and the SGEMM epilogue variant), and
2. that the GPU runs them correctly and fast.

Run these in order. Each step stops on the first failure. Use a release build, and leave
about 9 GiB free for the 30-qubit steps.

## 1. Shaders compile, GPU matches CPU (minutes)

```bash
FROST_REQUIRE_GPU=1 cargo test -p fb-cuda --release --test quantum --test nn --test gemm
```

`FROST_REQUIRE_GPU=1` turns "GPU engine unavailable → skip" into a failure, so a shader that
fails to compile shows up as an error with naga's message instead of a silent CPU fallback.

* `gpu_engine_matches_cpu_engine` runs random circuits on 1–18 qubits with 1-, 2- and
  multi-chunk layouts, so the pair kernel is exercised. It compares GPU and CPU amplitudes.
* `gpu_qft_roundtrip_multi_chunk` runs a 20-qubit QFT round trip across 8 chunks.
* `tests/nn.rs` compares every op on the GPU and CPU backends, including a whole
  transformer block.

## 2. The rest of the suite still passes

```bash
cargo test -p fb-cuda --release
```

## 3. 30 qubits (≈ 1–5 min each)

```bash
cargo test -p fb-cuda --release --test quantum -- --ignored --nocapture thirty_qubits_auto_engine
```

```bash
cargo run -p fb-cuda --release --example quantum_ghz -- 30
```

Expect P(x) > 0.9999 and |norm−1| < 1e-4. The output shows the engine, the passes over
memory and the timings. If the GPU faults or hangs:

* lower `FROST_Q_SUBMIT_MB` (for example to 512) to make each command buffer shorter;
* `FROST_Q_ENGINE=cpu` runs the same test on the CPU engine (expected ~1–2 min per QFT on
  the M4's cores);
* `FROST_Q_CHUNK_BITS=26` uses 512 MiB chunks if large bindings misbehave.

## 4. Throughput

```bash
cargo run -p fb-cuda --release --example nn_bench
```

```bash
cargo run -p fb-cuda --release --example nn_bench -- 2048 16 1024 4
```

```bash
cargo run -p fb-cuda --release --example with_vs_without
```

Record the GFLOP/s, tokens/s and QFT times in the README's "Measured" table.

## Knobs

| Variable | Effect |
|---|---|
| `FROST_Q_ENGINE=gpu\|cpu\|auto` | quantum engine for `Engine::Auto` |
| `FROST_Q_CHUNK_BITS=k` | amplitudes per chunk = 2^k (≤ 27) |
| `FROST_Q_SUBMIT_MB=n` | GPU traffic per quantum command buffer (default 2048) |
| `FROST_CPU_THREADS=n` | CPU engine threads |
| `FROST_NN_BACKEND=gpu\|cpu` | nn backend for `NnBackend::Auto` |
| `FROST_GEMM_CPU_MAX_FLOP`, `FROST_GEMM_TM` | existing SGEMM policy knobs |
| `FROST_VK_TIMEOUT_MS` | fb-gpu's per-submission timeout (default 60 s) |
