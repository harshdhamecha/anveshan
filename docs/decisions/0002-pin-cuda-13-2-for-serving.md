# 0002: Pin the CUDA 13.2 toolkit and NVIDIA driver 580 for model serving

- **Date:** 2026-12-08
- **Status:** Accepted

## Context

Hardware: RTX 5070 Ti (Blackwell, compute capability 12.0, 16 GB), Ubuntu 24.04.

Setting up vLLM on Dec 8 hit three problems in a row:

1. **Driver/library mismatch:** `nvidia-smi` failed with `Failed to initialize NVML: Driver/library version mismatch`. An automatic update had installed new driver libraries (580.196) while the kernel still ran the old driver module. Fixed by rebooting.
2. **Compiler/header mismatch:** `vllm serve` failed with `CUDA compiler and CUDA toolkit headers are incompatible`. FlashInfer compiles some kernels locally with the system `nvcc`, which was CUDA **13.5**. PyTorch (`2.14.0+cu132`) and FlashInfer's bundled headers expect CUDA **13.2**. `CUDA_HOME` was unset, so the newest `nvcc` on PATH was used.
3. **KV cache out of memory** at `--max-model-len 16384`; solved by tuning serving flags (see `serving/serve.sh`).

## Decision

- Install `cuda-toolkit-13-2` alongside the system default and point **only the serving script** at it (`CUDA_HOME=/usr/local/cuda-13.2` in `serving/serve.sh`). The script exits with an error if that toolkit is missing.
- Hold the driver and toolkit packages so automatic updates can't change them mid-project: all `580` driver packages (`nvidia-driver-580-open`, `nvidia-dkms-580-open` and their libraries) plus `cuda-toolkit-13-2` (`apt-mark hold`).
- Freeze the serving Python packages in `serving/requirements.lock`.

## Why this instead of the alternatives

- **Disable FlashInfer** (`VLLM_ATTENTION_BACKEND=FLASH_ATTN`): works, but it's a workaround that gives up FlashInfer kernels rather than fixing the mismatch.
- **Rebuild PyTorch for CUDA 13.5:** hours of work for no benefit to this project.
- **Change the system default CUDA:** could break other tools on the machine. Scoping the pin to `serve.sh` limits the impact.

## Consequences

- Driver and CUDA stay frozen until the holds are deliberately removed (`apt-mark unhold`).
- Kernel updates are still allowed. If `nvidia-smi` breaks after one, check `dkms status`.
- Upgrading vLLM later means checking which CUDA its PyTorch build expects and updating this pin to match.

## Interview note

The compiler/header error came from FlashInfer compiling kernels locally with whichever `nvcc` it found first. The lesson: on GPU machines, the driver, the CUDA toolkit used for compiling, and the CUDA version PyTorch was built with must all line up, and automatic OS updates can silently break that.
