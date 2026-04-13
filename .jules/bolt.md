## 2024-04-13 - Fast scaling for Llama 3 RoPE frequencies
**Learning:** Found a performance bottleneck in `unsloth/models/llama.py:apply_scaling` where `for freq in freqs:` processes RoPE frequencies element-by-element with Python control flow, which is very slow in PyTorch. Vectorizing this calculation with `torch.where` or boolean indexing yields a ~700x speedup.
**Action:** Replace `apply_scaling` with a vectorized implementation using boolean masking or `torch.where`.
