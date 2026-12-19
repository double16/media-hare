---
name: setup-development
description: Install and verify the native media-hare development tools on macOS, including Homebrew dependencies, the Python environment, and the separate Subtitle Edit seconv CLI. Use when asked to bootstrap or repair a local development setup.
---

Work from the repository root and follow CONTRIBUTING.md.

1. Check Homebrew, then run `brew bundle install --file=Brewfile`. If Homebrew is missing, use the official installer instructions linked in the guide. On other platforms, use the repository's documented container workflow.
2. Reuse a Python 3.12 `.venv` or create it with the documented `uv venv` command. Install both requirements files into it with `uv pip install`.
3. Run `./subtitle-edit --version` and check the settings next to the converter. If setup is missing, download the matching architecture's SeConv asset from the release pinned by Dockerfile and install it with the guide's commands. Use the available approval mechanism for writes to `/usr/local/bin`. Preserve existing customized settings unless replacement is requested.
4. For work that needs LanguageTool, use the documented Compose service once a Docker engine is available.
5. Verify the virtual environment's Python and pytest versions, FFmpeg, and the repository wrapper's version. Report any failed checks or installation steps still pending.
