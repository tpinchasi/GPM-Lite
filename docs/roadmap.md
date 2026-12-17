# Roadmap

GPM-Lite is a core: a pool of local, fixed-remote, hosted and rented hosts behind one endpoint,
with leases as the only spending authority. What is in it is described in [overview.md](overview.md)
and specified in [spec/](spec/); why each part is the way it is, in [decisions.md](decisions.md).
This page lists what is deliberately not in the core yet, and the questions still open.

## 1. Add-ons

Features that exist as designs or earlier implementations but are not part of the core. Each
would plug in through an existing interface or at the places mapped in
[lite/extension-points.md](lite/extension-points.md):

- More providers and engines — through the `gpm.providers` and `gpm.engines` entry points
  ([writing-a-plugin.md](writing-a-plugin.md)).
- Several models on one host, and making room on a host by unloading idle models.
- Serving plans: per-workload rules for where requests go, and substitute models.
- Speech output, picture and video generation, and sound.
- Answer caches in the pool and in the SDK.
- Request options such as priorities and deadlines.
- Kept volumes and parked machines for faster rented starts.
- Hosted-API budgets per application, and provider-account balances.
- On-premises sources: mirrors, CA files and proxies for the agent's downloads.

## 2. Deferred requirements

Known requirements deliberately not part of the current design — listed so they are picked up on
purpose rather than rediscovered.

| Requirement | Why it will matter |
|---|---|
| **Data trust per host** — a trust level on every host (own / private / untrusted), a maximum per pool, untrusted hosts opt-in | A tunnel or TLS protects the wire, not the machine: the operator of a rented marketplace host can read every prompt and completion sent to it ([threat-model.md](threat-model.md) T7) |
| **An overview across pools** | Several teams running separate pools; inside one pool, workloads already keep programs apart ([spec/workloads.md](spec/workloads.md)) |
| **A separate lane for short calls** | An embedding call of milliseconds can wait behind long generations |
| **A lease wrapper** — `gpm run … -- <command>` opens a lease, runs the command, closes it on exit | Removes forgotten leases |
| **Advanced bidding** — volatility-aware bids, re-bidding downward, market replay | Needs recorded market data and an answer to the questions below |
| **A type check in CI** | The suite and ruff catch most problems; a type checker would catch more |

## 3. Open questions

1. **Does each bidding provider charge the bid or a clearing price?** Decides whether re-bidding
   downward is worth building.
2. **Is price history available from the provider**, or only what the pool samples itself?
3. **On-demand fallback** — may a lease fall back to a non-interruptible instance when bidding
   fails or crosses the on-demand crossover, or should the run always wait? Off today.
