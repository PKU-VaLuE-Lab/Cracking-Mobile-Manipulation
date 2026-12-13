# SimplerEnv evaluation results

Activate the policy and simulator Python environments and set `STARVLA_PYTHON`,
`SIM_PYTHON`, and `SIMPLER_ENV_PATH` as needed. The `star_*.sh` scripts use active
PATH interpreters by default. Run commands from the repository root.

```bash
bash examples/SimplerEnv/eval_files/auto_eval_scripts/auto_collect_results/schedule_google_eval.sh \
  results/Checkpoints/example/checkpoints/steps_30000_pytorch_model.pt
```

This runs the eight Google Robot evaluations sequentially on the visible GPUs.
Logs are placed next to the checkpoint under `client_logs/`; `LOG_PATH` overrides
that location. Use `CUDA_VISIBLE_DEVICES` to select the available GPUs. Individual
`star_*.sh` recipes also accept a checkpoint as their first argument.

Inspect the result collection utilities in this directory for metric extraction.
Review the target directory before using `rm_pt.sh` to remove checkpoints.
