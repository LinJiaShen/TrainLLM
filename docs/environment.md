# Environment audit

The Phase I reference run used Windows 11 Enterprise build 26300, Python 3.12.4, an AMD Ryzen 7 5700X3D (8 physical and 16 logical cores) and 63.9 GiB visible RAM. The initial audit observed 38.4 GiB free RAM and 2.56 TiB free workspace storage. NVIDIA reported an RTX 5060 Ti with 16,311 MiB VRAM, of which 3,237 MiB was free at the audit. PyTorch reported `cuda.is_available() == False` with no CUDA build. No GPU measurements were taken.

The host Torch 2.2.1 CPU build completed a forward/backward AdamW step and finite CPU matrix products in FP32, BF16 and FP16. Its NumPy 2.5.3 bridge emitted an ABI warning. The isolated study environment used PyTorch 2.7.1+cpu, NumPy 2.2.6 and the exact versions in the two requirements files. FP32 was used for all training. The lower-precision checks establish arithmetic availability for one operation only.

The 10-step decoder pilot took 1.28 s including validation and checkpoint writing. Timed training steps processed about 46,300 non-padding tokens/s. Process peak resident memory was about 288 MiB. This supported the frozen 240-step per-model budget within five minutes per model.
