# Kaggle training prompt — paste this to the agent on the VPS

---

Context: we are moving neural-codec training off this weak VPS (2 vCPU,
2.9 GiB RAM) to a free Kaggle GPU. The repo is at
/home/minh/projects/code/metaDATA (or clone fresh:
https://github.com/whitericematterx/metaDATA.git). Everything needed is in
the `kaggle/` folder of the repo:

- `kaggle/train.py` — script kernel: clones the repo on Kaggle, ensures
  ffmpeg (apt, else static build), installs deps, trains 30 epochs on GPU
  (256x256, batch 16, base 32) via tools/run_pipeline.py, copies
  best.pt/last.pt/training_report.json to the kernel output.
- `kaggle/kernel-metadata.json` — GPU + internet enabled template.
- `kaggle/run_and_monitor.sh` — push + poll every 60s + download output.

Prerequisites (the account owner will have done these; NEVER ask them to
paste tokens/keys in chat):

1. Kaggle account with a `kaggle.json` placed at `~/.kaggle/kaggle.json`
   (chmod 600). Check only that the file exists and is not world-readable;
   never print its contents.
2. `YOUR_KAGGLE_USERNAME` in `kaggle/kernel-metadata.json` (`id` field)
   replaced with the owner's Kaggle username.
3. GPU enabled on the account (phone verification done if Kaggle required
   it). If the kernel errors about GPU/quota, report the exact message.

Your steps:

1. Stop any local CPU training still running on this VPS (it is superseded
   by the Kaggle run) and note that in EXPERIMENT_NOTES.md.
2. `chmod +x kaggle/run_and_monitor.sh`
3. `pip install kaggle` (system or venv), then verify auth:
   `kaggle kernels list --mine -p 1` must succeed. If auth fails, stop and
   report the exact error.
4. Run `./kaggle/run_and_monitor.sh` in the background, logging to
   `kaggle_run.log`. It pushes the kernel, polls status every 60 seconds,
   and downloads outputs to `kaggle_output/` when done.
5. While it runs: check the log every few minutes and post a brief status
   line (QUEUED/RUNNING/COMPLETE, elapsed time). If the kernel errors,
   capture the error text from the Kaggle log view
   (`kaggle kernels logs <id> -f` if supported, else say so) and report it.
   Common causes: GPU quota exhausted (wait and retry later only if told),
   internet disabled (check metadata), ffmpeg missing (train.py has a
   static-build fallback — verify it ran).
6. On completion: copy `kaggle_output/f2v_artifacts/*` into
   `metaDATA/artifacts/kaggle/`. Print `training_report.json` contents
   (baseline-vs-model metrics + CRC result). If time permits, regenerate
   pairs locally (`python tools/make_pairs.py`) and re-evaluate the Kaggle
   checkpoint with `python tools/evaluate.py --checkpoint
   artifacts/kaggle/last.pt` to cross-check.
7. Final report: kernel id + status history, wall-clock time, metrics
   (baseline vs model), whether CRC passed, artifact paths/sizes, and any
   errors. Update EXPERIMENT_NOTES.md throughout. Do not commit .pt files
   or kaggle.json to git.
