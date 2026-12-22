# ens_plus_rl demo setup

The live demo can run the five-member seed-42 `ens_plus_rl` model. Its model weights are stored separately because the weights ZIP is about 2.26 GB. The application ZIP includes the API changes and deployment files.

The ensemble contains four saved DeBERTa and RoBERTa classifiers plus a Qwen2.5-1.5B LoRA adapter. The adapter requires the public Qwen2.5-1.5B base weights. Deployment downloads the base into the Codespace, runs on CPU, and serves the PairSense UI and API on port 8000.

Place `ens_plus_rl_weights.zip` at `/home/codespace/ens_plus_rl_weights.zip`, then run `bash deploy/codespaces/deploy_ensemble.sh`. The script builds the CPU image, unpacks the weights, downloads the Qwen base, checks readiness and runs a sample prediction before reporting success. If verification fails, it restores the previous demo container.

The first prediction loads the models and can take a few minutes on Codespaces CPU. Later requests still run the five model members sequentially.
