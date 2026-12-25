#!/usr/bin/env python3
"""Run the project's scripts by stage number.

Usage (from any folder):
    python3 scripts/run_stages.py 0 1 2          # run these stages, in order
    python3 scripts/run_stages.py all            # every stage (long)
    python3 scripts/run_stages.py 7 --kumo-device cuda --kumo-size small \
        --kumo-context 8000 --kumo-estimators 2 --kumo-batch 500
    python3 scripts/run_stages.py --install-kumo # pip install structured-data-models==0.4.0
    python3 scripts/run_stages.py --list         # show the stage list

Options:
    --catboost-gpu   make CatBoost train on the CUDA GPU (needs an NVIDIA GPU)
    --install-kumo   pip install structured-data-models==0.4.0 (for Kumo Tabular)
    --no-stop        keep going after a failed command (default: stop)

Used by .github/workflows/cloud-run.yml. The stage list matches the stage
cells of colab/opaq_run_all.ipynb and the list in README.md
("How to run the code").

Every command runs from the project root with the same Python
(sys.executable). The exit code is the first failing command's code.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUB_SITE = os.path.join(ROOT, "scripts", "colab_site")
KUMO_PIN = "structured-data-models==0.4.0"   # same version as the M1 run

STAGES = [
    ("0", "data and first checks", [
        "scripts/clean_opaq.py",
        "scripts/make_example_sheet.py",
        "scripts/reliability_check.py score",
        "scripts/reliability_check.py restr_score",
        "scripts/reliability_check.py adjustment",
        "scripts/reliability_check.py absadjustment",
        "scripts/sim_recovery.py",
        "scripts/sim_recovery.py 0.0",
        "scripts/partb_model.py",
        "scripts/week3_robustness.py",
    ]),
    ("1", "rounds 1-3 (numpy only)", [
        "scripts/model_race.py",
        "scripts/model_race_drivers.py",
        "scripts/model_race_by_subset.py",
        "scripts/make_model_race_fig.py",
        "scripts/make_nn_subset_fig.py",
    ]),
    ("2", "gradient boosted trees", [
        "scripts/model_race_gbdt.py",
        "scripts/model_race_gbdt_why.py",
        "scripts/model_race_gbdt_by_subset.py",
        "scripts/make_gbdt_subset_fig.py",
        "scripts/model_race_extra_feat.py",
    ]),
    ("3", "tuned neural net", [
        "scripts/model_race_nn_tune.py",
        "scripts/model_race_nn_tune_why.py",
        "scripts/model_race_nn_tune_by_subset.py",
    ]),
    ("4", "rounds 4-7", [
        "scripts/model_race_cat_tune.py",
        "scripts/model_race_blend.py",
        "scripts/model_race_blend2.py",
        "scripts/model_race_stack.py",
    ]),
    ("5", "round 8 by subset (long)", [
        "scripts/model_race_stack_by_subset.py",
    ]),
    ("6", "extra checks (local_*)", [
        "scripts/local_raw_class_check.py",
        "scripts/local_refs_cheap.py",
        "scripts/local_refs_oof.py",
        "scripts/local_anchor_fair_label.py",
        "scripts/local_holdout_study.py",
        "scripts/local_compare_round8.py",
    ]),
    ("7", "Kumo Tabular (5 folds + summary)", None),   # built in kumo_commands()
    ("8", "progress decks", [
        "scripts/make_progress_deck.py",
        "scripts/make_progress_deck_year11.py",
    ]),
]
STAGE_BY_ID = {sid: (label, cmds) for sid, label, cmds in STAGES}


def make_env(args):
    env = dict(os.environ)
    env["OPAQ_CATBOOST_GPU"] = "1" if args.catboost_gpu else "0"
    env["PYTHONPATH"] = COLUB_SITE + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("HF_HOME", "/tmp/hf_kumo")      # Kumo model weights
    return env


def run_command(cmd, env, label):
    argv = [sys.executable] + shlex.split(cmd)
    print(f"\n>>> [{label}] {' '.join(argv[1:])}", flush=True)
    t0 = time.time()
    code = subprocess.run(argv, cwd=ROOT, env=env).returncode
    print(f"<<< exit {code} after {time.time() - t0:.0f} s", flush=True)
    return code


def install_kumo(env):
    print(f"\n>>> [kumo install] pip install {KUMO_PIN}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", KUMO_PIN],
                   cwd=ROOT, env=env, check=True)
    probe = ("import torch, sdm; print('structured-data-models', "
             "getattr(sdm, '__version__', '?'), '| torch', torch.__version__, "
             "'| CUDA:', torch.cuda.is_available())")
    subprocess.run([sys.executable, "-c", probe], cwd=ROOT, env=env, check=False)


def kumo_commands(args):
    device = args.kumo_device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    tag = (f"full_{args.kumo_size}_c{args.kumo_context}"
           f"_e{args.kumo_estimators}")
    common = (f"scripts/local_kumo_run.py --device {device} --size {args.kumo_size} "
              f"--context {args.kumo_context} --estimators {args.kumo_estimators} "
              f"--batch {args.kumo_batch}")
    return [
        f"{common} --mode final --fold -1 --threads {args.kumo_threads} --tag {tag}",
        f"{common} --mode combine --threads 1 --tag combine",
    ]


def main():
    ap = argparse.ArgumentParser(
        description="Run the project scripts by stage number.")
    ap.add_argument("stages", nargs="*",
                    help="stage numbers 0-8, or 'all' (default: none)")
    ap.add_argument("--list", action="store_true", help="show the stage list and exit")
    ap.add_argument("--catboost-gpu", action="store_true",
                    help="CatBoost trains on the CUDA GPU (needs an NVIDIA GPU)")
    ap.add_argument("--install-kumo", action="store_true",
                    help=f"pip install {KUMO_PIN} (Kumo Tabular)")
    ap.add_argument("--no-stop", action="store_true",
                    help="keep going after a failed command")
    ap.add_argument("--kumo-device", default="auto",
                    choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--kumo-size", default="small",
                    choices=("small", "medium", "large"))
    ap.add_argument("--kumo-context", type=int, default=8000)
    ap.add_argument("--kumo-estimators", type=int, default=2)
    ap.add_argument("--kumo-batch", type=int, default=500)
    ap.add_argument("--kumo-threads", type=int, default=4)
    args = ap.parse_args()

    if args.list:
        for sid, label, cmds in STAGES:
            n = len(cmds) if cmds else 2
            print(f"  stage {sid}  {label}  ({n} commands)")
        print("\nSame stages as colab/opaq_run_all.ipynb and README.md.")
        return 0

    wanted = []
    for s in args.stages:
        if s == "all":
            wanted.extend(sid for sid, _, _ in STAGES)
        elif s in STAGE_BY_ID:
            wanted.append(s)
        else:
            sys.exit(f"Unknown stage {s!r}. Use --list to see the stages.")
    wanted = list(dict.fromkeys(wanted))

    env = make_env(args)
    if args.install_kumo:
        install_kumo(env)
        if not wanted:
            return 0

    t_all = time.time()
    first_fail = 0
    for sid in wanted:
        label, cmds = STAGE_BY_ID[sid]
        if sid == "7":
            cmds = kumo_commands(args)
        print(f"\n===== stage {sid}: {label} ({len(cmds)} commands) =====", flush=True)
        for cmd in cmds:
            code = run_command(cmd, env, f"stage {sid}")
            if code != 0:
                first_fail = code or 1
                if not args.no_stop:
                    print(f"\nStopped: {cmd} failed (exit {code}).", flush=True)
                    return first_fail
    print(f"\nDone: {len(wanted)} stage(s) in {(time.time() - t_all) / 60:.1f} min")
    return first_fail


if __name__ == "__main__":
    sys.exit(main())
