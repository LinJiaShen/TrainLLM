# Reproduction

The first block contains offline verification followed by the full Phase I CPU run. The three-step smoke command alone is sufficient for a quick check. Use Python 3.12.4 in a virtual environment. Activate it according to your platform and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e .
python -m pip check
python -m pytest -q
python -m trainllm.study --mode smoke --steps 3
python -m trainllm.verify runs/metrics.json
python -m trainllm.verify experiments/manifests/index.json --manifest
python -m trainllm.study --mode pilot --steps 10 --work runs/pilot --output runs/pilot.json
python -m trainllm.study --mode research --steps 240 --work runs/research --output runs/research.json
python -m trainllm.verify runs/research.json
```

Use `--resume` with the original checkpoint directory, identical training settings and a total step count equal to or greater than the saved step. Keep independent runs in separate work directories.

The optional Pythia studies require an internet connection on first use. The immutable model revision is shared by adaptation and RAG. Set `HF_HUB_DISABLE_XET=1` if needed for ordinary HTTPS downloads. Defaults store weights and checkpoints under ignored `runs/`.

```sh
python -m pip install -r requirements-pretrained.txt
python -m trainllm.pretrained --rank 0 --output runs/pythia-0.json
python -m trainllm.pretrained --rank 2 --output runs/pythia-2.json
python -m trainllm.pretrained --rank 8 --output runs/pythia-8.json
python -m trainllm.rag
python -m trainllm.policy_study
python scripts/figures.py
```

The figure renderer reads the checked-in evidence by default. Pass `--results runs --output runs/figures` to render your new results. Timing and process memory vary between runs. [Manifest index](../experiments/manifests/index.json).
