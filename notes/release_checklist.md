# Release checklist

Go through this before making the repository public.

## 1. Run the check

Use a full clone with every branch, so that no history is skipped:

```bash
git fetch --all --prune          # add --unshallow for a shallow clone
python scripts/check_public_ready.py
```

Exit code 0 means nothing was found, 1 means problems and 2 means the check could not run.

| It reports | What counts |
|---|---|
| `secret` | GitHub, AWS, Google, Slack and Hugging Face tokens, `sk-` keys, private key blocks, hard-coded passwords or tokens, `.env` and key files |
| `private path` | A home folder such as one under `/home/` or `/Users/`. Colab's `/content/` is allowed. |
| `large file` | Over 5 MB (`--max-mb` changes it), and model weight files of any size |
| `scratch file` | Temporary, backup, editor, log and cache files |
| `history` | The clone is shallow |

It reads tracked files, untracked files that `.gitignore` does not exclude, every file version
and name in history, and commit messages, on all local and fetched refs.

If something is found in history only, deleting the file is not enough. Revoke a leaked secret
first, then decide whether to rewrite history.

## 2. Check by hand

The script cannot judge these.

- [ ] Delete the `signing-test` branch.
- [ ] Commit author and committer emails become public. List them with
      `git log --all --format='%ae%n%ce' | sort -u`.
- [ ] Watch `samples/wav2lip_baseline_result.mp4` and confirm you may share the face and voice.
- [ ] Look through the notebooks and notes for anything personal that is not a path or a token.
- [ ] The signup form in `docs/index.html` collects email addresses: check where they go and
      what the page promises about them.
- [ ] There is no `LICENSE` file. Decide what applies to your own code; `src/models/` stays
      non-commercial.
- [ ] The tests are green on `main`.

Then change the visibility in Settings, Danger Zone.

## Last run
2026-12-10, full clone, `main` and `signing-test`, before this checklist was committed:
exit code 0. The largest file in history was the sample video at 1.7 MB.

## Limits
- Only known patterns are matched. A clean result is not proof that nothing is private.
- Text inside images, videos, archives and other binary files (including UTF-16 text) is not read.
- GitHub issues, pull requests, releases and Actions logs are not checked.
