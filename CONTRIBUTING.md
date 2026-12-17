# Contributing to GPM-Lite

Thank you for looking. GPM-Lite sits in the request path of other people's applications and
spends their money unattended, so the bar for changes is deliberately high — and the tests are
built to let you clear it without a GPU or a cloud account.

## Getting set up

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```sh
git clone https://github.com/tpinchasi/GPM-Lite.git && cd GPM-Lite
uv sync --all-packages        # one workspace, three packages, and the dev tools
uv run pytest -n auto         # the default suite, in parallel: no GPU, no cloud account
uvx ruff check client/src server/src agent/src tests
```

Every default test runs against the fake provider and fake engines, over real sockets; nothing
in it can reach a real provider or spend money. A few tests are timed against real servers, and
on a loaded machine one may fail where it passes alone. Run each failure again on its own
(`uv run pytest <its id>`): one that passes alone was slowed by the load; one that fails alone
is a real failure.

Two opt-in suites need something extra, and neither runs by default:

```sh
uv run pytest -m simulation     # a whole pool against a moving market, minutes long
uv run pytest -m integration    # needs a local Ollama holding the models the tests name
```

## Turn on the secret check

Once per clone. It refuses any commit that carries a key, token or private key: a credential
committed to a public repository is published, and a later commit does not take it back.

```sh
brew install gitleaks            # or see https://github.com/gitleaks/gitleaks
git config core.hooksPath .githooks
```

Never commit with `--no-verify`. Credentials belong in the environment or in gitignored files
(`env`, `pool.yaml`), never in code, tests or docs; tests use keys that are obviously not real.
CI scans every pull request again.

## Sign your work

We use the [Developer Certificate of Origin](https://developercertificate.org/): a one-line
statement that you wrote the patch, or otherwise have the right to submit it under this
project's licence. Add it with `git commit -s`, which appends:

```
Signed-off-by: Your Name <you@example.com>
```

Pull requests without a sign-off cannot be merged. There is no separate CLA.

## What a good change looks like

- **Tests that would fail without your change.** Assert the behaviour, not the implementation.
- **Nothing that can spend money in a test.** Everything goes through the fake provider; the
  whole suite must stay runnable offline.
- **A package whose source changed raises its version** (`client/`, `server/`, `agent/` — its
  `pyproject.toml`, and for the agent `gpm_agent.__version__` too) and says what changed in
  [CHANGELOG.md](CHANGELOG.md). CI checks this against the pull request's base.
- **Comments explain why, not what.** The code says what it does.

## Recording decisions

If you change *why* something works the way it does, record it in two places:

- a numbered entry in [docs/decisions.md](docs/decisions.md) — the next `L<n>` — saying what was
  decided, why, and what was rejected;
- the relevant file in `docs/spec/`, which says how things are, without the history.

If your change contradicts an existing decision, say so and supersede it explicitly rather than
editing it silently. A fact the design rests on that nobody has checked goes in the "Unverified
assumptions" table until it is checked.

## Things that will be asked of any change touching money or credentials

- A lease is the only thing that can spend. Nothing may rent without one.
- Every cap and ceiling is re-checked by the supervisor *after* a strategy returns. Strategies
  are advisory; the caps are not.
- The account credential never reaches a rented host, a log, an event, an API response or a
  browser.
- The app key, the admin key and a provisioning key are never interchangeable.

## Plug-ins

Providers, engines and strategies are the places GPM-Lite is meant to be extended without
forking — see [docs/spec/plugin-interfaces.md](docs/spec/plugin-interfaces.md) and
[docs/writing-a-plugin.md](docs/writing-a-plugin.md); larger add-ons start from
[docs/lite/extension-points.md](docs/lite/extension-points.md). A new provider should pass the
same scripted scenarios the fake provider does. A plug-in runs with the supervisor's full
authority; we will not merge one that needs more.

## Reporting a security problem

Not through an issue — see [SECURITY.md](SECURITY.md).
