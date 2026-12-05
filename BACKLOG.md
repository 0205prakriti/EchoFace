# EchoFace feature backlog

A scheduled run picks the **first unchecked item** below, builds it, tests it, ticks it off and commits. One item per day.

## Rules for each run
- One item per run. Keep the change small enough to finish and test in a single session.
- Work on CPU only. Do not rely on a GPU, on photos of real people, or on the owner's private files.
- Write tests (`pytest`) that pass without model weights. If a feature needs weights, test the logic around them and say what was not tested.
- Our own code goes in `src/`. Do not copy more Wav2Lip code. `src/models/` is non-commercial and stays labelled that way.
- Never fake a result. If something could not be verified, write that in the commit message body and in the notes.
- Commit as the repo's usual author, with no co-author or session lines. Use a conventional message (`feat:`, `fix:`, `docs:`, `test:`, `ci:`).
- If tests fail or the item cannot be finished, push nothing. Leave the item unchecked and add one line under it saying what blocked it.
- Do not touch `docs/` (the landing page), accounts, payments, or anything outside this repo.

## Queue
- [x] **1. Patch module with tests.** Move the notebook's Wav2Lip patch code into `src/inference/patch_wav2lip.py` (idempotent, fails loudly on unexpected code). Tests run it twice on a fixture copy of the relevant lines.
- [x] **2. One-command runner.** `python -m src.inference.run --photo P --audio A --out O [--smooth 0.7]`: pins and clones Wav2Lip if missing, applies the patch, cleans the inputs (plain file names, 16 kHz mono audio, first 30 s), runs inference without a shell. `--dry-run` prints the command. Tests cover awkward file names and the dry run.
- [x] **3. CI.** GitHub Actions workflow that installs the CPU dependencies and runs the tests on every push.
- [x] **4. Audio check.** `src/preprocess/audio_check.py` warns when audio looks like music or noise instead of speech, is clipped, too quiet, or too long. Tests use synthetic signals.
- [x] **5. Photo check.** `src/preprocess/photo_check.py` warns about small, blurry, dark or overexposed photos and about no face or several faces. Tests use synthetic images and a mocked detector.
- [x] **6. Smoothing v2.** Add an adaptive filter (for example a one-euro filter) next to the fixed blend. Compare with `scripts/measure_mouth_jitter.py` and record the table in `notes/`.
- [x] **7. Feathered mouth blend.** Replace the hard paste of the mouth patch with a feathered mask to soften the seam. Add a seam metric and test it.
- [x] **8. README rewrite.** Accurate, easy to skim: what works, a quick start, an architecture diagram, results, and an honest roadmap.
- [x] **9. Local demo app.** A small Gradio app: upload a photo and audio, choose smoothing, see the video. Runs the one-command runner underneath. Document how to start it.
- [x] **10. Evaluation harness.** Run a folder of photo and audio pairs, write a CSV of jitter and acceleration per result, and summarise it.
- [x] **11. Doctor command.** `python -m src.doctor` checks ffmpeg, Python packages, the Wav2Lip folder and the checkpoint, and prints one clear pass/fail line each with a fix hint. Tests mock the checks.
- [x] **12. Config file.** Optional `echoface.toml` for default smoothing, checkpoint and Wav2Lip folder; command-line flags override it. Tests cover precedence and a bad file.
- [x] **13. Photo auto-prepare.** `src/preprocess/photo_prepare.py` crops to a square around the face (detector passed in, mocked in tests) and resizes. Wire it into the runner behind `--auto-crop`.
- [x] **14. Audio prepare.** Optional loudness normalisation and leading/trailing silence trim in the runner (`--normalize`). Tests use synthetic signals.
- [x] **15. One-euro post-process.** `--filter one-euro` in the runner smooths the lower-face region of the finished video with `smoothing.py`. Tests use a synthetic video; record the measured jitter in `notes/`.
- [ ] **16. Feathered post-process.** `--feather N` in the runner softens the mouth seam with `blend.py`. Tests use a synthetic video and the seam metric.
- [ ] **17. Lip-sync proxy metric.** `src/eval/sync_proxy.py` correlates audio energy with mouth opening. Label it a proxy, not SyncNet. Tests use synthetic signals; add it to the evaluation CSV.
- [ ] **18. Gallery script.** `scripts/make_gallery.py` builds a contact sheet PNG of frames from result videos for the README. Tests use synthetic videos.
- [ ] **19. Packaging.** `pyproject.toml` with an `echoface` console command and `demo` and `dev` extras. A test checks the entry point resolves.
- [ ] **20. Public-readiness check.** `scripts/check_public_ready.py` scans the tree and history for secrets, large files, stray scratch files and private paths, and exits non-zero on problems. Add `notes/release_checklist.md`.
- [ ] **21. Final polish.** Update the README results from the evaluation harness (measured numbers only), add `CHANGELOG.md` for v0.1.0, and make sure every README command still works. Do not tag or publish.

## Needs the owner (not for scheduled runs)
Target: final product public by Dec 18. The owner is available until Dec 9 and away Dec 10-18, so the items below are best done by Dec 9.
- Delete the `signing-test` branch, then make the repo public (Settings, Danger Zone) after item 20 passes
- Diffusion-based generator
- Real-time inference, which needs measurements on a real GPU
- SyncNet training and the dataset access it needs
- Speed numbers on a T4 (the cells are already in notebook 02)
- Judging real-photo quality by eye
