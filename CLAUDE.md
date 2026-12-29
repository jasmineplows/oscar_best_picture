# Grok Bot jobs

- Work only on a `job/<slug>` branch. Never commit to main or master.
- Write or keep the acceptance test first. Don't delete or weaken it.
- Don't push to main/master, don't force-push, don't merge PRs unless the user explicitly asked to merge that PR.
- Open a PR when the acceptance test passes (if remote exists). Leave it for the user to review and merge.
- Stay inside this repo. Don't read or write secrets, tokens, or credential files.
- Use `/tmp/oscar_venv/bin/python` and `/tmp/oscar_venv/bin/pytest` for Python commands.
