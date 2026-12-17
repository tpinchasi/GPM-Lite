# Release Checklist

What has to be true at every release of GPM-Lite. The safe defaults below are each held in place
by a test, mapped in [threat-model.md](threat-model.md) §6.

## 1. Versions and changelog

- [ ] Every package whose source changed since the last release has a raised version
      (`client/`, `server/`, `agent/` — `pyproject.toml`, and for the agent
      `gpm_agent.__version__`), and `uv lock` has been run.
- [ ] [CHANGELOG.md](../CHANGELOG.md) has an entry for the release, naming each package's version.
- [ ] The app contract (`X-GPM-Contract`), the control API and each plug-in interface
      (`interface_version`) carry a new version where they changed.

## 2. vLLM's locked sets

- [ ] For each vLLM version the agent supports — the newest vLLM release at least, and the one
      before it so a rollback has its set — run `tools/vllm-lock <version>` (`uv` on PATH; it reads
      PyPI and installs nothing). It writes one set for each Python 3.11–3.14 and each processor,
      x86_64 and aarch64, or none if any fails. All of a run's sets are resolved from PyPI as it
      stood when the run began (`--exclude-newer`; the summary names that moment), so run it once
      per version for every Python and processor together, never set by set.
- [ ] Read its summary before committing `agent/src/gpm_agent/vllm_sets/`: the driver floor (a CUDA
      major its table does not name refuses the set — add the major's least driver, from NVIDIA's
      CUDA Compatibility guide, first), the glibc, and the size. Remove the sets of versions no
      longer supported. The sets ship inside the agent: the release carries them, and a machine's
      `latest` is the newest of them.

## 3. Safe defaults still hold

- [ ] A fresh install binds loopback only and refuses a non-loopback listener without TLS, for
      the router and the control API alike (T4).
- [ ] No request is served without the app key; no control call without the admin key; the
      keys are never interchangeable (T2, T3).
- [ ] Nothing rents without a lease; a lease that can rent cannot be created without a dollar
      cap (T11).
- [ ] Only catalogued models are ever resolved; the request path cannot reach a pull (T9, T10).
- [ ] The account credential appears in no log, no event, no API response and on no rented
      host (T5, T6).

## 4. Tests and scans

- [ ] The default suite passes with no cloud account and no GPU (`uv run pytest -n auto`), and
      `uvx ruff check client/src server/src agent/src tests` is clean.
- [ ] The whole-pool simulation passes (`uv run pytest -m simulation`).
- [ ] `gitleaks git --redact` finds nothing in the history being published.
- [ ] The dependency audit passes (CI's `dependencies` job).

## 5. Packages

- [ ] Build the wheels into an empty `dist/`: `uv build --package gpm-server --wheel`, and the same
      for `gpm-client` and `gpm-agent`. Check each holds what the package needs at run time: the
      console's static files and the agent's `vllm_sets/`.
- [ ] Attach the three wheels to the GitHub release with a `SHA256SUMS` file, and tag the
      release so that `deploy/gpm-deploy <tag>` can install it.
