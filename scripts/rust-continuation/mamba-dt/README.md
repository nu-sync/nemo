# Pinned MLX Mamba time-step source

MLX 0.32.4 emitted these 112,825 UTF-8 bytes when compiling Nemo's fused Mamba time-step graph on a public replay. The capture uses MLX's named-library ABI and keeps the bytes handed to Metal, including the existing encoding of copyright comments. The retained file contains shader declarations and the fused operation body. No audio, tokens or model weights are needed to stage it.

The pinned MLX library used for the capture had SHA-256 `d8c9393d584e781393c3effccfccd8ba85ad0c70264edaf9f897dca9875375c6` and compiled the source as Metal Shading Language 4.0 with safe math settings. The filename is the SHA-256 of the source. The stager and worker verify it independently.

The source preserves the notices in the original generated preamble. The adjacent license files record the terms for each included part.

- [MIT](LICENSE) from the MLX wheel covers the Apple MLX sources. [Pinned MLX release](https://github.com/ml-explore/mlx/releases/tag/v0.32.4)
- [Apache 2.0](LICENSE-APACHE) accompanies `cexpf.h`, whose preamble credits Apple Inc., NVIDIA Corporation and Filipe RNC Maia. [Pinned MLX cexpf.h](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/kernels/cexpf.h)
- [BSD two-clause notice](LICENSE-EXPM1F) preserves Norbert Juffa's terms in `expm1f.h`. [Pinned MLX expm1f.h](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/kernels/expm1f.h)

The Mamba time-step source and the native short expert shader both carry the MLX-generated Metal definitions for `hypot` and `fp8_e4m3`. The short expert adds a blocked weight reader to the pinned MLX NVFP4 gather. The notices below accompany both shaders.

- [PyTorch Metal notice](LICENSE-PYTORCH-METAL) corresponds to the `hypot` implementation cited in MLX. [Pinned PyTorch Metal source](https://github.com/pytorch/pytorch/blob/a82aae9d4a7827849ce50f31c4c7ee8f278d05f5/c10/metal/utils.h#L521)
- [Functional Algorithms notice](LICENSE-FUNCTIONAL-ALGORITHMS) accompanies the `hypot` implementation cited by PyTorch. [Pinned Functional Algorithms source](https://github.com/pearu/functional_algorithms/blob/7dbbfd7db225b1c202e0e364fc435423ccf52dbe/functional_algorithms/algorithms.py#L168)
- [PyTorch Float8 notice](LICENSE-PYTORCH-FLOAT8) corresponds to the conversion code cited in MLX's `fp8_e4m3`. [Pinned PyTorch Float8 source](https://github.com/pytorch/pytorch/blob/e3643e1e0e923f0fc063dfab6f45c956d568919d/c10/util/Float8_e4m3fn.h#L148)
