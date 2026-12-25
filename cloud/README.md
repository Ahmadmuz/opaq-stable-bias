# Run in the cloud (GitHub Actions) — no load on your Mac

The workflow `.github/workflows/cloud-run.yml` runs the project scripts on
GitHub's cloud machine. Nothing runs on your Mac. `scripts/run_stages.py`
holds the stage list; the Colab notebook (`colab/opaq_run_all.ipynb`) has
the same stages for GPU runs.

## Stages

| Stage | What it runs | Time on the M1 |
| ----- | ------------ | -------------- |
| 0 | data and first checks | a few minutes |
| 1 | rounds 1-3 (numpy only) | ~15 min |
| 2 | gradient boosted trees | ~25 min |
| 3 | tuned neural net | ~48 min |
| 4 | rounds 4-7 | ~39 min |
| 5 | round 8 by subset (long) | ~70 min |
| 6 | extra checks (`local_*`) | ~45 min |
| 7 | Kumo Tabular (5 folds + summary) | ~19 min |
| 8 | progress decks | fast |

`all` runs every stage. `python3 scripts/run_stages.py --list` prints the
list in a terminal.

## How to start a run

1. **Ask in chat** (Freebuff with the GitHub app connected): for example
   "run stages 3 and 4 in the cloud" or "run Kumo in the cloud". The run is
   started for you with the cloud-run workflow, and the status and log are
   read back. The result is the downloaded artifact `opaq-out` (a zip of
   `out/`) or the run page:
   https://github.com/Ahmadmuz/opaq-stable-bias/actions/workflows/cloud-run.yml
2. **By hand**: open the same Actions page, choose **cloud-run**, press
   **Run workflow**, and type the stage numbers, for example `2 3 4`.

## Inputs

| Input | Default | Meaning |
| ----- | ------- | ------- |
| `stages` | `0` | stage numbers, for example `0 1 2`, or `all` |
| `kumo_device` | `cpu` | device for stage 7 (GitHub's standard runners have no GPU) |
| `kumo_size` | `small` | Kumo model size: `small`, `medium` or `large` |
| `kumo_context` | `8000` | rows of labeled context Kumo reads |
| `kumo_estimators` | `2` | Kumo ensemble size |
| `kumo_batch` | `500` | query rows per prediction batch |

## Limits and notes

- The runner is `ubuntu-latest`: 4 vCPUs, 16 GB RAM, no GPU. A GitHub job
  stops after 6 hours; the workflow sets 350 minutes. Run the long stages
  (5, 6, 7) on their own.
- Public repositories do not pay for standard runner minutes. This
  repository is public.
- The workflow only reads the repository (`contents: read`). It does not
  commit anything back. Results are in the run's artifact `opaq-out`:
  `out/` plus `cloud_run_log.txt`.
- No GPU on GitHub's runners, so stage 7 (Kumo) runs on the CPU there. For
  a GPU run (bigger `kumo_context`, `kumo_size` medium or large), open
  `colab/opaq_run_all.ipynb` in Google Colab and pick a GPU runtime.
- CPU numbers can differ a little from the saved `out/` files because the
  machine and package versions differ (see README.md, Colab section).
