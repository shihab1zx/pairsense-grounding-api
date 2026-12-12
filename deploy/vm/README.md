# Cloud deployment (live demo)

Two supported paths:

| Path | Use it when | Time |
|---|---|---|
| **Single VM + Docker Compose** | you need a public demo URL and a real deployment today | ~10 min |
| **Kubernetes (EKS/GKE)** | you want the multi-AZ production topology from the design document | ~45 min |

Everything below uses free tiers/credits. Set a budget alert first (AWS Budgets,
GCP Budget, or Azure Cost Management) and tear the VM down after the demo.

## 1. Single VM (recommended for the bonus demo)

Sizing:
- **DeBERTa primary on GPU:** `g5.xlarge` (1× A10G, 4 vCPU, 16 GB) — AWS, or a
  `gpu1-standard-4`-class VM on GCP. Spot/preemptible is fine for the demo.
- **Default configuration (no GPU):** `c7g.xlarge` / `c6i.xlarge` (4 vCPU, 8 GB).

Steps:

```bash
# 0) create the VM with deploy/vm/cloud-init.yaml as user-data
#    open only 22/80/443 in the security group / firewall

# 1) copy the repository (model artifact included, weights excluded by .gitignore)
scp -r pairsense ubuntu@<vm-ip>:/opt/

# 2) configure secrets (never commit .env.prod)
ssh ubuntu@<vm-ip>
cd /opt/pairsense
cp deploy/vm/.env.prod.example .env.prod
# set DOMAIN, API_KEYS, ADMIN_TOKEN, REDIS_PASSWORD, GRAFANA_PASSWORD
openssl rand -hex 32   # generate each secret

# 3) deploy
sudo bash deploy/vm/bootstrap.sh

# 4) verify
curl -s https://<domain>/version | jq
curl -s https://<domain>/readyz | jq

# 5) live demo, including the kill switch
export API_KEY=<one key from API_KEYS>
export ADMIN_TOKEN=<ADMIN_TOKEN from .env.prod>
python scripts/demo.py --base-url https://<domain> \
  --api-key "$API_KEY" --admin-token "$ADMIN_TOKEN"
```

DNS: point an `A` record for `DOMAIN` at the VM's elastic IP before step 3 so
Caddy can obtain a Let's Encrypt certificate. If you do not have a domain, use
`DOMAIN=localhost` and test over `http://<vm-ip>` (no TLS), or use `sslip.io`:
`DOMAIN=<vm-ip>.sslip.io`.

### Deploying the DeBERTa checkpoint

The Colab run saves the primary checkpoint under
`full/runs/deberta_cons_l1.0/seed42/model/` in Google Drive. Copy that folder to
`models/deberta_cons_l1.0/` (it must contain `config.json`,
`model.safetensors` or `pytorch_model.bin`, tokenizer files, and
`sentencepiece.bpe.model`). Then set `PRIMARY_KIND=deberta` in `.env.prod`
(and switch `FALLBACK_KIND` to `tfidf`) and re-run the bootstrap:

```bash
sudo bash deploy/vm/bootstrap.sh
```

`bootstrap.sh` detects `PRIMARY_KIND=deberta`, builds `Dockerfile.gpu` (the CPU
image has no torch), and starts Compose with `--no-build`. Do not run
`docker compose up --build` manually for the GPU path: it would rebuild the CPU
Dockerfile and overwrite the GPU image tag.

If the checkpoint is missing, the service still starts: the readiness endpoint
reports `degraded` and every request is served by the configured fallback. That
is the failure mode the demo intentionally exercises.

## 2. Kubernetes (multi-AZ)

```bash
kubectl apply -f deploy/k8s/00-namespace-config.yaml
kubectl apply -f deploy/k8s/10-deployment.yaml
kubectl apply -f deploy/k8s/20-hpa.yaml
kubectl apply -f deploy/k8s/30-ingress.yaml
kubectl apply -f deploy/k8s/40-networkpolicy.yaml
kubectl apply -f deploy/k8s/50-servicemonitor.yaml

# GPU nodes + DeBERTa checkpoint:
kubectl patch deployment pairsense-api -n pairsense --type=strategic \
  -p "$(cat deploy/k8s/gpu-patch.yaml)"
```

Prerequisites: an ingress-nginx controller, cert-manager, kube-prometheus-stack
(or the Prometheus Operator), and a managed Redis reachable from the cluster.
Use at least 3 nodes spread over 2–3 zones; the deployment has hard zone/host
topology spread and a PodDisruptionBudget of 2.

## Teardown

```bash
# VM
docker compose -f docker-compose.yml -f docker-compose.prod.yml down -v
# then terminate the instance and release the elastic IP

# Kubernetes
kubectl delete namespace pairsense
```

## Cost guardrails

- AWS Budgets alert at $20 (actual) and $10 (forecast).
- Use spot for the GPU demo; stop the instance (not just the container) when idle.
- Keep Prometheus retention at 15 days; the demo stack stores <1 GB.
- The whole single-VM demo costs roughly **$0.05–$0.15/hour** without GPU, or
  **$0.40–$1.00/hour** with a spot/on-demand A10G.
