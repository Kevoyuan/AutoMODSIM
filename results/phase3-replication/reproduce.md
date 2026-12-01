Use source revision eabfeb2 and the CPU environment recorded under each run's config.json. Install the project and authenticate Codex CLI. Start from the repository root in a fresh checkout. The study uses separate run directories and the same CLI editor prompt in each run. Each revision has access to its own development history. All three runs shared the same machine and provider account.

```sh
repo=$PWD
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for i in 1 2 3; do
  mkdir -p "runs/phase3-replication/run$i"
  (
    cd "runs/phase3-replication/run$i" || exit 1
    "$repo/.venv/bin/automodsim" research --out evidence --agent coding \
      --iterations 21 --budget 5 --fem-budget 420 --seconds 21600 \
      --experiment-seconds 900 --patience 21 --agent-env HOME --agent-env CODEX_HOME \
      --agent-command "$repo/.venv/bin/python" "$repo/automodsim/codex_editor.py"
  ) &
done
wait
```

For a fresh comparison, copy the evaluation script to an empty results directory directly under results/ before running it. It caches rows alongside itself, and the numerical controller requires fresh raw output directories. With PYTHONPATH=. run evaluate_runs.py control, then evaluate_runs.py blind. The latter verifies the frozen source against the controller and records the selected revision chain. Live editing is stochastic. Compare row-level outcomes rather than expecting identical sources.
