# Local ens_plus_rl demo

The local launcher uses the five seed-42 members from `ens_plus_rl_weights.zip`, with equal probability averaging and `reversible_only` decoding. It also requires the Qwen2.5-1.5B base model for the LoRA member. The base is stored in `models/ens_plus_rl/qwen_base` and inference uses local files.

From this repository in PowerShell, run

```powershell
.\run_ensemble_local.ps1
```

Open `http://127.0.0.1:8002/`. Keep the terminal open while using the demo. Press Ctrl+C to stop it. Use `-Port 8003` if the default port is occupied.

The first prediction loads the models and can take several minutes on CPU. The ensemble runs its members sequentially to reduce memory usage. The response identifies the model as `ens-plus-rl-seed42` and the tier as `primary`.

## Preparing another local environment

Create a Python 3.12 virtual environment in `.venv` and install the repository with the `ensemble` extra. Extract the contents of `ens_plus_rl_weights.zip` into `models/ens_plus_rl` so that `manifest.json` is directly inside that directory. Download `Qwen/Qwen2.5-1.5B` into `models/ens_plus_rl/qwen_base` using `huggingface_hub.snapshot_download`. The large weights and virtual environment are excluded from Git.
