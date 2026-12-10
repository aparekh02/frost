# vk-probe

A minimal Vulkan compute submit for bisecting the asahi_m4 (Mac mini M4) GPU hang that
`frostd gpu-selftest` triggers on its first compute job.

With no flags it does the plainest compute job possible: a normal descriptor set, a
host-visible allocation, one dispatch that writes 42, and one fence with a 5 s timeout.
Each flag adds back one thing frost's fb-gpu does, and `--frost` turns all of them on:

| flag | fb-gpu behaviour it adds |
|---|---|
| `--push` | `VK_KHR_push_descriptor` |
| `--dmabuf` | exportable dma-buf allocation (dedicated); CPU access through mmap of the fd |
| `--dedicated` | `VkMemoryDedicatedAllocateInfo` |
| `--cached` | prefer a `DEVICE_LOCAL\|HOST_CACHED` memory type |
| `--robust` | `robustBufferAccess` |
| `--bounds` | naga `ReadZeroSkipWrite` bounds checks |
| `--pushconst` | 32 B push constants (result = `p.v + 1`) |
| `--numwg` | shader reads `gl_NumWorkGroups` |
| `--dynrender` | Vulkan 1.3 `dynamicRendering` enabled |
| `--barriers` | trailing COMPUTE→HOST memory barrier |
| `--transfer` | `TRANSFER_SRC\|DST` buffer usage |
| `--size N` | buffer size (`--frost` uses 4 MiB) |
| `--cpu` | use llvmpipe instead of the GPU (safe) |

```bash
(cd tools/vk-probe && toolbox run -c frost-build ~/.cargo/bin/cargo build --release --offline)
tools/vk-probe/bisect.sh          # on the host, right after a reboot
```

`bisect.sh` runs the baseline first, then each flag on its own, then `--frost`. Every run
is a separate process. It stops at the first failure, because the GPU stays wedged until
a reboot. Results are appended to `tools/vk-probe/results.log`.

How to read the result:
- **The baseline fails:** compute is broken in the driver itself. Run frost with
  `FROST_VK_DEVICE=cpu` on this machine.
- **One flag fails:** that feature trips the driver. Avoid it in fb-gpu on asahi.
- **Every single flag passes but `--frost` fails:** two or more features interact.
  Bisect combinations, e.g. `bisect.sh "--push --dmabuf" ...`.
