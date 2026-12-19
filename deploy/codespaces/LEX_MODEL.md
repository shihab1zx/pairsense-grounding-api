# Lex model available for the live demo

The available four-label checkpoint is `lex_stage1/cls4_41a1c7fa5c3a` inside
`dico_nli_results_20261219_174005.zip`. It contains a DeBERTa sequence
classifier and works with the API's four directional labels.

This is the available **stage-1 lex checkpoint**. It is not the final
`ens_plus_rl` ensemble and must not be reported as that ensemble's result. The
results archive does not include the final ensemble weights.

The weights file is about 738 MB, so it is excluded from the live-demo ZIP
(the submission form accepts files up to 100 MB). To run this checkpoint, first
extract the checkpoint's config, tokenizer files, and `model.safetensors` to
`/home/codespace/models/deberta_lex_stage1_cls4` in the Codespace. Then build
the CPU image with `docker build --build-arg INSTALL_DEBERTA=1 -t
pairsense/api:lex .` and start it with:

```bash
docker run -d --name pairsense-ui --restart unless-stopped \
  -p 8000:8000 \
  -v /home/codespace/models/deberta_lex_stage1_cls4:/app/models/deberta_lex_stage1_cls4:ro \
  -e PRIMARY_KIND=deberta \
  -e PRIMARY_PATH=/app/models/deberta_lex_stage1_cls4 \
  -e FALLBACK_KIND=tfidf \
  -e FALLBACK_PATH=/app/models/tfidf_directional.joblib \
  -e MODEL_DEVICE=cpu \
  -e PRIMARY_TIMEOUT_MS=20000 \
  -e REQUEST_TIMEOUT_MS=25000 \
  -e CACHE_ENABLED=false \
  pairsense/api:lex
```
