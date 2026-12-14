# CUDA-Graphed Zero-Loop 1-Pass `ERC1` Multi-Adapter Runtime (`lora_1pass`)

Incremental vLLM seam patch stacking directly on top of
`experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm/0001..0024`
for `candidate-84` image builds:

- `vllm/0025-Wire-1-pass-adapter-aliases-in-BaseServing.patch`:
  delegates alias validation, per-alias sampling defaults, server-authoritative
  `extra_args["ds41_lora_1pass"]` marking, served model name echo, and
  `("ds41_lora_1pass", model_name)` prefix-cache block-hash isolation to
  `spark_ds41.direct_io.lora_endpoint`.

All runtime logic lives inside `packages/spark_ds41`:

- `spark_ds41.cluster_features` (`LoRA1PassAdapterSpec`, `get_lora_1pass_adapters`)
- `spark_ds41.direct_io.lora_endpoint`
- `spark_ds41.tilelang.lora_1pass`
- `spark_ds41.model.lora_1pass`
- `spark_ds41.model.model_state` (`0024` multi-case CUDA graph specialization)
