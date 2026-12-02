# HDML: Hierarchical Decision Mamba-Liquid

Hierarchical sequence-to-control architecture for real-time legged locomotion, robotics, and adaptive game AI:

- **Macro Tier (10-20 Hz)**: Mamba-3 selective state-space backbone with built-in rotary state-space embeddings (RoPE) and trapezoidal discretisation (`mamba_ssm.Mamba3` on CUDA; custom portable PyTorch Mamba-3 for ONNX/CPU export).
- **Micro Tier (50-300 Hz)**: Rectified Flow Matching action-chunk generator paired with a Closed-form Continuous-time (CfC) liquid neural ODE filter (`ncps`) for smooth, disturbance-resilient actuation.
- **Plan Supervision & Offline RL**: Phase-Aware Chunk Execution (`PACEController`) for deviation-triggered replanning, plus HiQC critic and PAVE value-guided regularization.
- **Deployment Runtime**: CUDA-graph closed-loop runner (`HDMLGraphRunner`) for PyTorch/GPU and lean ONNX export (`dist/deployment/*.onnx`) for CPU, Unity Sentis, Unreal Engine (NNE), and .NET/C# (`Microsoft.ML.OnnxRuntime`).

---

## Architecture Overview

```
Observations + RTG + Actions + Timesteps
                 │
                 ▼
      Cross-Modal Fusion Encoder
                 │
                 ▼
   Macro Tier: Mamba-3 + RoPE Backbone ──► Subgoal + Latent + Next-State (PACE)
                 │
                 ▼
   Micro Tier: Flow Matching + CfC ODE ──► Real-Time Control Action (50-300 Hz)
```

---

## Benchmark Results

### Unitree A1 Locomotion (12-DoF, RTX 4070 SUPER)

Same 100k-step dataset, equal compute/hyperparameters, 10 evaluation episodes (`results/rebuild_unitree/fair_benchmark.json`):

| Model | Params | Latency | Return | Jerk |
| :--- | :---: | :---: | :---: | :---: |
| **HDML** | 1.42M | 8.60 ms | **1495.3** | 0.0628 |
| Decision RNN | 1.01M | 1.18 ms | 1454.0 | 0.0640 |
| IQL | 0.31M | 0.28 ms | 1452.3 | 0.0623 |
| Decision Transformer | 1.21M | 2.44 ms | 1449.1 | 0.0733 |
| MLP-BC | 0.08M | 0.31 ms | 1343.9 | 0.0663 |
| Diffusion | 0.16M | 6.89 ms | 960.3 | 0.2118 |

### Production ONNX & C# CPU Runtime (`tests_csharp/`)

Measured on CPU with `Microsoft.ML.OnnxRuntime 1.31.0` under .NET 8:

| Model Target | Batch / Context | P50 Latency | Rate | Working Set (RAM) | Parity vs PyTorch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unitree A1 Locomotion** (`hdml_unitree_a1_action_only.onnx`) | 1 / 20 | **1.80 ms** | 556 Hz | 85.0 MB | $3.28 \times 10^{-7}$ |

---

## Quickstart

### 1. Environment Setup

Requires Python 3.10+ (tested on Python 3.11) and CUDA 12/13 for native Mamba-3 kernels.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install mamba-ssm --no-build-isolation
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

### 2. Verification (Tests, Lint, Type Check)

```bash
# Run full test suite (Python unit/integration + CPU ONNX & C# parity)
pytest -rs -q

# Static checks
flake8 hdml tests tests_cpu scripts
mypy hdml
```

### 3. ONNX Export & C# CPU Benchmark

Generated `.onnx` artifacts are placed in `dist/deployment/` (gitignored):

```bash
# Export a trained checkpoint to lean action-only ONNX
python scripts/export_onnx.py \
  --config configs/unitree_a1_cfc_strong.yaml \
  --checkpoint checkpoints/rebuild_unitree/unitree_a1/best_model.pt \
  --output dist/deployment/hdml_unitree_a1_action_only.onnx \
  --action-only

# Run .NET 8 C# ONNX Runtime benchmark on CPU
dotnet run --project tests_csharp -- \
  --model dist/deployment/hdml_unitree_a1_action_only.onnx \
  --prop-dim 35 --action-dim 12 --iters 100
```

### 4. Training, Evaluation & CLI

Use `scripts/hdml_cli.py` or standalone scripts in `scripts/`:

```bash
# Offline training
python scripts/train_offline.py --config configs/unitree_a1_cfc_strong.yaml

# Benchmark Unitree A1
python scripts/benchmark_unitree_a1.py

# Unified CLI subcommands
python scripts/hdml_cli.py --help
```

Available CLI subcommands in `scripts/hdml_cli.py`:
- `train-foundation`: Pre-train multi-embodiment HDML-Foundation model.
- `evaluate-transfer`: Few-shot adaptation to a target robot morphology.
- `benchmark-foundation`: Multi-embodiment transfer and latency benchmark.
- `train-baseline` / `benchmark-baselines`: Train and compare against DT, RNN, MLP, Diffusion, IQL, and ablation baselines.
- `collect-data`: Collect offline trajectory datasets.
- `export-onnx`: Export trained checkpoints to ONNX.

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `hdml/models/` | Mamba-3 native & portable backbones, CfC liquid head, Flow Matching policy, HiQC critic, cross-modal fusion, baselines, ablations |
| `hdml/training/` | Offline HDML & baseline trainers, HiQC/PAVE/Grad-CAPS/flow losses |
| `hdml/evaluation/` | Closed-loop evaluator, `PACEController`, MuJoCo/Unitree A1 envs, perturbations, metrics |
| `hdml/deployment/` | `HDMLGraphRunner` (CUDA graphs) and ONNX exporter (`export_hdml_to_onnx`) |
| `hdml/data/` | Trajectory datasets, episode preprocessing, multi-embodiment dataset, data collector |
| `hdml/utils/` | YAML config loaders and `rliable` statistical metrics |
| `configs/` | Environment, foundation, and ablation YAML configurations |
| `scripts/` | Training, benchmarking, plotting, video recording, and ONNX export entrypoints |
| `tests/`, `tests_cpu/`, `tests_csharp/` | PyTorch test suite, CPU ONNX parity tests, and .NET 8 C# runtime benchmark |

---

## Documentation

- [SETUP_AND_DOCS.md](SETUP_AND_DOCS.md): Detailed installation, hardware setup, and reproducible benchmark commands.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): Reproducibility checklist and seed/environment notes.
- [docs/ONNX_DEPLOYMENT.md](docs/ONNX_DEPLOYMENT.md): ONNX export pipeline, C# Unity Sentis integration, and C++ game engine runtime.
- [docs/OPERATIONAL_FIXES_2026-10-20.md](docs/OPERATIONAL_FIXES_2026-10-20.md): PACE, CfC rollout, and CUDA-graph execution semantics.

## License

[Apache 2.0](LICENSE)
