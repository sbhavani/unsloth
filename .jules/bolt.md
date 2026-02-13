## 2025-02-18 - [Fast GEMV Buffer Allocation]
**Learning:** `torch.empty` inside a tight inference loop (`fast_gemv` for BS=1) adds measurable overhead due to Python allocation and potential CUDA stream sync.
**Action:** Always check if temporary buffers in frequently called kernels (like `fast_gemv`) can be allocated once globally and resized/reused, similar to `fast_dequantize`.
