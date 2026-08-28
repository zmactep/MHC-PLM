# MHC-PLM

MHC-PLM is a core-aware protein language model for joint MHC class II binding-affinity
(BA) and eluted-ligand presentation (EL) prediction. It uses pinned ESM-C backbones,
peptide-to-MHC cross-attention, explicit forward and
reverse 9-mer binding registers, multi-allelic multiple-instance pooling, and a context
branch restricted to the EL task.

## Architecture at a glance

![MHC-PLM network architecture](docs/assets/mhc-plm-architecture.svg)

The paired weights-only model release is
**[zmactep/MHC-PLM](https://huggingface.co/zmactep/MHC-PLM)**. Hugging Face contains the
Model Card, ensemble manifest, adapter/head weights, and weight license; all source code,
training configurations, tests, and experiment metrics live in this GitHub repository.
The default predictor is the four-member ensemble selected on a fold-1 subset that shares
no peptide 9-mer with the training folds. `stage4` is also available as the fastest and
best individual checkpoint.

This is a research release, not a clinical model and not a demonstrated state-of-the-art
claim. Direct same-row comparisons with NetMHCIIpan, MixMHC2pred, pMHChat, and other current predictors,
five-fold validation, external temporal validation, and confidence intervals remain
necessary for such a claim.

## Results

The ensemble was selected only on the core-disjoint subset and then frozen before the
full-fold audit.

| Evaluation | Composite | BA AUROC | BA AP | BA Pearson | EL AUROC | EL AP |
|---|---:|---:|---:|---:|---:|---:|
| Core-disjoint selection | 0.866341 | 0.879578 | 0.843251 | 0.749431 | 0.963304 | 0.873052 |
| Frozen full-fold audit | **0.857258** | **0.888150** | **0.852977** | **0.765403** | **0.964408** | **0.811073** |

The full-fold audit contained 21,794 BA and 1,516,156 EL examples after removing the
fixed model-selection rows. EL prevalence was 0.08165. The best individual model,
ESMC-300M `stage4`, obtained full-fold composite 0.852588; the frozen ensemble improved
this by 0.004671. ESMC-600M was weaker individually than the optimized 300M trajectory,
but contributed complementary errors to the ensemble.

## Installation

Install [uv](https://docs.astral.sh/uv/) and clone this repository. Python 3.10 is pinned.

```bash
uv python install 3.10
uv sync --locked --extra gpu
```

The lock file uses the vendored Transformers 4.57.6 wheel that was used for the study and
contains the required ESM-C integration. The first inference run downloads the pinned
Biohub ESM-C base snapshots and approximately 49 MB of MHC-PLM adapter/head weights.

## Inference

Run the frozen ensemble:

```bash
uv run --locked --extra gpu mhc2-plm-predict \
  --input examples/input.tsv \
  --output predictions.tsv
```

Run only the best individual checkpoint when latency or memory matters:

```bash
uv run --locked --extra gpu mhc2-plm-predict \
  --input examples/input.tsv \
  --output predictions-stage4.tsv \
  --members stage4
```

The ensemble members are loaded sequentially, so peak model memory is approximately one
backbone plus one interaction head rather than all four backbones at once. CUDA is
selected automatically; MPS and CPU are supported through `--device`, but will be slower.

### Input format

Input is a tab-separated file with these columns:

| Column | Required | Description |
|---|---|---|
| `id` | no | Stable row identifier; generated from row number if absent. |
| `task` | yes | `ba` or `el`. |
| `peptide` | yes | Peptide sequence, at least 9 residues. |
| `alleles` | yes | One or more allele labels separated by semicolons. |
| `mhc_sequences` | yes | Corresponding MHC-II pseudosequences, same order and delimiter. |
| `context` | no | Twelve-residue processing context for EL. Missing values become 12 `X` residues. |

The EL context follows the NetMHCIIpan convention: three upstream residues, the first
three peptide residues, the last three peptide residues, and three downstream residues.
Unknown flanks may be represented by `X`. For multi-allelic samples, provide all candidate
allele names and pseudosequences separated by `;`; the model pools over them as latent
alternatives.

The output contains the arithmetic-mean ensemble score and every selected member score.
BA scores use the normalized affinity target where larger means stronger binding;
`predicted_affinity_nm` is the inverse transform `50000^(1-score)`. EL scores are useful
for ranking but are not calibrated clinical probabilities. Neither task currently emits
the percentile ranks used by NetMHCIIpan.

To use already downloaded release files without network access:

```bash
uv run --locked --extra gpu mhc2-plm-predict \
  --model-dir /path/to/MHC-PLM-model-repo \
  --input examples/input.tsv \
  --output predictions.tsv
```

Every adapter file is checked against the SHA-256 recorded in `ensemble.json` before it
is loaded.

## Training data preparation

The project does not redistribute the NetMHCIIpan training pack. Download the public
archive from the official DTU Health Tech page and preserve its expected hash:

```bash
mkdir -p data/source
curl -L \
  https://services.healthtech.dtu.dk/suppl/immunology/NetMHCIIpan-4.3/NetMHCIIpan_train.tar.gz \
  -o data/source/NetMHCIIpan-4.3-training.tar.gz
shasum -a 256 data/source/NetMHCIIpan-4.3-training.tar.gz
# expected: bde8e21addba99ed8a2202f5c6aff40d653cddc425aa728fb5b9378c3aaa2261
./scripts/prepare_data.sh
./scripts/prepare_core_disjoint.sh
```

The deterministic preparation pipeline creates 7,724,026 records across five original
folds and 640 gzip shards. It also creates the fixed 16,384-row model-selection set and a
stricter fold-1 subset after excluding every peptide with a training-overlapping 9-mer.

## Training

Download the pinned base models and launch a configuration on one CUDA GPU:

```bash
./scripts/prefetch_models.sh
./scripts/run_rental_gpu.sh
./scripts/run_study_gpu.sh configs/study-esmc-300m-stage2.toml
./scripts/run_study_gpu.sh configs/study-esmc-300m-stage3.toml
./scripts/run_study_gpu.sh configs/study-esmc-300m-stage4.toml
```

The historical main trajectory is staged: stage 2 initializes from the original 300M
run, stage 3 from stage 2, and stage 4 from stage 3. The independent replica has its own
three configurations. The 600M model is trained independently. Configurations and
benchmarks for 6B are retained as negative planning evidence, but the full 6B quality run
was intentionally cancelled after 600M failed to improve over 300M.

For batch evaluation and comparison:

```bash
uv run --locked --extra gpu mhc2-plm-evaluate \
  --config configs/study-esmc-300m-stage4.toml \
  --checkpoint runs/study-esmc-300m-stage4/best.pt \
  --full-fold

uv run --locked mhc2-plm-summarize \
  --runs-root runs \
  --output-json results/study-summary.json \
  --output-tsv results/study-summary.tsv
```

## Architecture and optimization

- ESMC-300M or ESMC-600M encoder at pinned revisions.
- Rank-16 LoRA on all backbone linear layers.
- 256-dimensional interaction space and two 8-head peptide-to-MHC cross-attention blocks.
- Enumeration of every overlapping 9-mer in forward and reverse orientations.
- Smooth masked log-mean-exp pooling over allele, register, and orientation.
- Separate BA and EL heads; processing context is visible only to EL.
- BA Huber loss on normalized affinity and weighted EL binary cross-entropy.
- AdamW, separate backbone/head learning rates, warmup, cosine decay, gradient clipping,
  and a weak register-entropy penalty.

The public experiment record and machine-readable evidence are in:

- [`results/`](results/) — machine-readable metrics, histories, and comparisons;
- [`configs/`](configs/) — all training and benchmark configurations.

## Reproducibility checks

```bash
uv lock --check
uv run --locked pytest -q
uv run --locked ruff check .
```

The original offline experiment bundle additionally passed a deep verifier over all
7,724,026 prepared rows, 21 cached model files, checkpoint loading, and an offline
ESMC-300M forward pass. The full server result registry contained 307 files and was
verified locally by SHA-256 before the training VM was released.

## Limitations

- Architecture and ensemble selection were performed on one official fold.
- Exact peptides are disjoint across train/test, but 62.9% of unique fold-1 peptides
  contain at least one 9-mer observed in training; the core-disjoint analysis addresses
  this only for model selection.
- Published numbers from other MHC-II predictors are not directly comparable unless
  predictions are generated on exactly the same rows.
- The ensemble is not calibrated, does not output percentile ranks, and has not been
  validated for clinical decision-making.
- Multi-fold, leave-one-allele-family-out, temporal, per-allele, calibration, and paired
  bootstrap evaluations remain future work.

## Licensing and citation

MHC-PLM source code is MIT-licensed. The released adapter/head weights are governed by
[`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md) and require users to comply with the current
terms for the separately downloaded ESM-C base models and NetMHCIIpan-derived training
data. The DTU archive and complete ESM-C base checkpoints are not redistributed here.

Please cite NetMHCIIpan 4.3, ESM-C, and this repository as appropriate. A
machine-readable citation stub is provided in [`CITATION.cff`](CITATION.cff).
