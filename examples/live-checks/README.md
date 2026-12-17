# Live checks

Programs that check a running pool end to end, on real machines and real providers — what the
test suite, which runs against fakes, cannot. Each folder is one check: its code, the plans and
declarations it sends, and the pictures it uses, named by URL with their checksum (nothing binary
is kept in git). Each is also an example of the feature it checks, written to be read.

They are run by hand, before a release and after a change to what they cover. **Anything that
can spend refuses to start without `--spend-up-to`**, the most it may spend, and holds itself to
it — through the workload's lease for rented machines, and by adding up what each answer cost for
hosted APIs. A check that creates a workload ends it, even when a check fails.

```sh
cd examples/live-checks
pip install ../../client pillow
export GPM_URL=http://127.0.0.1:8080          # the router
export GPM_API_KEY=...                        # an app key
export GPM_CONTROL_URL=http://127.0.0.1:8081  # the control API
export GPM_ADMIN_KEY=...                      # an admin key: operator checks only
```

| Check | What it covers | Spends |
|---|---|---|
| [06-hosted-api](06-hosted-api) | A hosted API on the shared pool, streamed and not; its route and cost; the SDK's route | Cents |

[live.py](live.py) is what they share: the addresses and keys, a check that says what it saw, and
the few calls each makes.
