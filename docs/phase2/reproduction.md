# Phase II reproduction

For an offline smoke check use the repository README. The commands below reproduce the complete Phase II study, with separate CPU, pretrained and CUDA requirements. Run from the TrainLLM checkout with Python 3.12.4. Use the existing Phase I CPU environment, or create a separate environment and install `requirements-pretrained.txt`. The archived evidence is under `experiments/phase2`. All commands write fresh results and downloaded weights under ignored `runs/`.

```powershell
python -m pip install -r requirements-pretrained.txt
python -m pip install --no-build-isolation -e .
python -m pytest -q
python -m trainllm.verify experiments/manifests/index.json --manifest
python -m trainllm.phase2.archive
python -m trainllm.study --mode research --steps 240 --work runs/phase2/phase1-replay-checkpoints --output runs/phase2/phase1-reproduction.json
python -m trainllm.verify runs/phase2/phase1-reproduction.json
python -m trainllm.phase2.generalization --base runs/phase2/phase1-replay-checkpoints/decoder.pt
python -m trainllm.phase2.accelerator --device cpu
python -m trainllm.phase2.cache --device cpu --base runs/phase2/phase1-replay-checkpoints/decoder.pt
```

The measured generalization and cache commands used the original local Phase I decoder at `runs/research/decoder.pt`, their default path. The Phase I replay reproduced all three measured test perplexities exactly. Checkpoint identity was not checked. Run the original Pythia adaptation commands to recover adapters under `runs/pretrained` if they are absent. The model repositories are ungated and pinned to immutable revisions. Set the optional Hugging Face environment variable below to use ordinary HTTPS downloads.

```powershell
$env:HF_HUB_DISABLE_XET = '1'
python -m trainllm.pretrained --rank 0 --output runs/phase2/pythia-baseline-recovery.json
python -m trainllm.pretrained --rank 2 --output runs/phase2/pythia-rank2-recovery.json
python -m trainllm.pretrained --rank 8 --output runs/phase2/pythia-rank8-recovery.json
python -m trainllm.phase2.pythia_diagnosis
python -m trainllm.phase2.instruction_original
python -m trainllm.phase2.rag
python -m trainllm.phase2.dense
```

For accelerator measurements, keep the CPU environment and use a new virtual environment. The device needs a compatible NVIDIA driver. This run used the official PyTorch Windows CUDA 12.8 wheel. Recover the decoder checkpoint as above.

```powershell
python -m venv runs/phase2-gpu
$gpuPython = 'runs/phase2-gpu/Scripts/python.exe'
& $gpuPython -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $gpuPython -m pip install numpy==2.2.6 psutil==7.0.0 pytest==8.3.5 transformers==4.52.4 peft==0.15.2 tokenizers==0.21.1 accelerate==1.16.0 huggingface-hub==0.36.2
& $gpuPython -m pip install --no-build-isolation -e .
& $gpuPython -m pytest -q tests/test_phase2_cuda.py
& $gpuPython -m trainllm.phase2.accelerator --device cuda --precision fp32
& $gpuPython -m trainllm.phase2.accelerator --device cuda --precision bf16
& $gpuPython -m trainllm.phase2.accelerator --device cuda --precision fp16
& $gpuPython -m trainllm.phase2.cache --device cuda --base runs/phase2/phase1-replay-checkpoints/decoder.pt
& $gpuPython -m trainllm.phase2.instruction --device cuda
```

The instruction command also supports `--device cpu`. Run figures from the CPU environment using the pinned Matplotlib in `requirements.txt`.

```powershell
python -m trainllm.verify experiments/phase2/manifest.json --manifest
python scripts/phase2_figures.py
python scripts/phase2_figures.py --data runs/phase2 --out runs/phase2/figures
```

GPU startup, run time and peak process memory depend on desktop and driver activity. Index sizes are representations reported in the artifacts. They are not comparable measurements of total process memory. See the [report](report.md) and [frozen protocol](protocol.md).
