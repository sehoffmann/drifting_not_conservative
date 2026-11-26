# Drifting Fields are not Conservative -- MNIST / Fashion-MNIST

Code for the MNIST and Fashion-MNIST experiments in "Drifting Fields are not
Conservative" (NeurIPS 2026).

## Data

MNIST / Fashion-MNIST are downloaded automatically on first run. For evaluation, reference batches (50k samples) must be generated in `refs/`:

```bash
uv run python -m kscore.reference -d mnist   -o refs/ref_mnist_train0_50000.npz
uv run python -m kscore.reference -d fashion -o refs/ref_fashion_train0_50000.npz
```

## Train

```bash
# single run: dataset, loss, kernel width
uv run python -m kscore.train -d mnist -l lapl_sharp -k 0.20

# full width sweep for log-KDE Laplace-#
uv run exps/mnist_1.sh lapl_sharp
```

**Supported arguments:**
- `-d/--dataset` (mnist|fashion|cifar10, default mnist)
- `-l/--loss` see below
- `-k/--kernel-width` (default 0.5)
- `-p/--p-norm` (default 2.0)
- `--seed` (default 42)

Checkpoints go to `run_{seed}/{run_name}/`.

**Supported losses:**
- `drift_lapl`: original Deng drifting algorithm, Laplace kernel
- `drift_rbf`: original Deng drifting algorithm, Gauss kernel
- `naive_drift_lapl`: fixed drifting algorithm, Laplace kernel
- `naive_drift_rbf`: fixed drifting algorithm, Gauss kernel
- `rbf`: log-KDE, Gauss kernel
- `lapl_sharp`: log-KDE, Laplace-# kernel
- `matern_sharp`: log-KDE, Matern-# kernel
- `rq_sharp`: log-KDE, rational quadratic sharp kernel

## Inference

```bash
uv run python -m kscore.inference run_42/<run>/checkpoints/step_12000.pt   # one checkpoint
uv run scripts/sweep_inference.py run_42/                           # all in a dir
```

Samples are written to `samples_0_50000.npz` in the run directory.

## Evaluate

```bash
uv run python -m kscore.evaluator refs/ref_mnist_train0_50000.npz \
    run_42/<run>/samples_0_50000.npz --out metrics.json
uv run scripts/sweep_eval.py run_42          # batch over a run dir

```

Then collect all results:
```bash
uv run scripts/collect.py run_42/ -o results.csv
```


## Reproduce the paper (3 seeds)

For each loss:
```bash
uv run exps/mnist_0.sh $loss
uv run exps/mnist_1.sh $loss
uv run exps/mnist_2.sh $loss
```

Then run inference:
```bash
uv run scripts/sweep_inference.py run_42/
uv run scripts/sweep_inference.py run_123/
uv run scripts/sweep_inference.py run_321/
```

Then evaluate:
```bash
uv run scripts/sweep_eval.py run_42/
uv run scripts/sweep_eval.py run_123/
uv run scripts/sweep_eval.py run_321/
```

Then collect everything:
```bash
uv run scripts/collect.py run_42 run_123 run_321
```

## Cite as

```bibtex
@inproceedings{franz2026drifting,
    title     = {Drifting Fields are not Conservative},
    author    = {Leonard T. Franz and Sebastian Hoffmann and Tim Weiland and Bernhard Sch{\"o}lkopf and Georg Martius},
    booktitle = {Advances in Neural Information Processing Systems},
    volume    = {39},
    year      = {2026},
}
```