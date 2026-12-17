# GPM in an on-premises data center

A guide for running a pool over GPU servers you own — dozens to hundreds of Linux machines, NVIDIA
or AMD cards. It says what works on the current release, how to write the pool's hosts from an
inventory, and how to turn off what the pool's own machine would otherwise fetch from the internet.
Each server's agent fetches its engines and models from the public sources (below), so each server
must reach them.

## What works today

| Need | How |
|---|---|
| Each GPU server in the pool | A `fixed-remote` host: routed after `local` and before anything rented (D4). One `hosts:` entry per server — written from your inventory (below) |
| The engine installed and kept current | The server's agent installs and runs Ollama, vLLM or whisper.cpp where you allow it: `gpm-agent init --engine auto --install-engines --start-at-login` — vLLM on Linux with an NVIDIA card of compute capability 8.0 or higher, Ollama anywhere else, an AMD card included |
| Several cards per server | Automatic, from the agent's facts: a vLLM copy of each model per card (D107); an Ollama server per NVIDIA card where the models fit one card, else one across them all (D190, D191) |
| A secure path to each server | An SSH tunnel per host, its host key pinned (D30), the agent reached through a second forward; or `https` to an agent serving your CA's certificate (`tls_certfile`, `tls_keyfile` in its settings; `verify: /path/to/ca.pem` on the pool's side) |
| HTTPS for the apps, the console and the control API, with your CA's certificate | Given when the pool starts, beside or instead of the file: `gpm serve --tls-certfile /etc/gpm/pool.pem --tls-keyfile /etc/gpm/pool.key` (or `GPM_TLS_CERTFILE`, `GPM_TLS_KEYFILE`; an encrypted key's password from `--tls-keyfile-password-file`); both listeners serve it, the control API its own with `--control-tls-…`. Clients trust your CA with `GPM_CA_FILE`, `--ca-file` or the SDK's `verify=`. A renewed certificate is served from the next restart ([console-and-control-api.md](spec/console-and-control-api.md) §1.1) |
| The pool's machine without internet | The pool's own lookups turned off (below); each server's agent still reaches the public sources (below) |
| Maintenance | Drain, out of service, return — one host at a time, from the console, `gpm` or the control API; the router follows the file without a restart (D113) |
| Several teams | A workload per team, with its key, lease, budget and latency target (D115); named app keys on the shared workload (D193); a team's program creating its own workloads within a grant (D117) |
| Data that must stay inside | A pool with no `rented:` section and no hosted hosts cannot send anything out at all |

## The pool's hosts, from an inventory

[`examples/hosts-from-inventory.py`](../examples/hosts-from-inventory.py) turns a CSV your own
tooling exports — `id,address[,engine][,workers]`, one server per line — into the `hosts:` section
of the pool's file: each server a `fixed-remote` host over an SSH tunnel, its agent through a
second forward, its agent's key read from a variable named after the host. It is an example to
adapt (your SSH user, ports, workers), and it refuses a line it cannot write safely rather than
write half a file.

```sh
python examples/hosts-from-inventory.py inventory.csv > hosts.yaml
# put the section into a copy of pool.yaml, then:
gpm config plan -f pool.yaml.new    # what the change does, before anything moves
gpm config apply -f pool.yaml.new   # applied; the router follows it without a restart
```

Each agent's key is printed once by `gpm-agent init` on its server; give it to the pool's machine as
the variable the host names (`AGENT_KEY_GPU_R12_07=…` in the supervisor's environment — never in the
pool's file). Every server is its own entry and its own variable, and a rotated key reaches the
pool when the supervisor restarts.

## The pool's machine without internet

The supervisor looks a few things up on the internet by default. Turn each off in the pool's file:

```yaml
pool:
  price_list_url: null        # the public price list the console proposes hosted prices from (D176)
directory:
  refresh_hours: 0            # the default: the model directory is never refreshed unasked
  look_up_sizes: false        # no build's published size is read from Ollama's site or the hub (D207)
  ollama_library: false       # Ollama's library is never read
  hub_builds: none            # no vLLM build is looked up on the hub
```

and state each build's `size_gb` in the catalog, since nothing will look it up. A pool with no
`rented:` section rents nothing, so it asks no provider and looks up no engine image (D177); one with
no hosted hosts calls no hosted API. If a mirror of the hub can be reached from the pool's machine,
`HF_ENDPOINT` in the supervisor's environment points its hub lookups there instead.

## Each server's agent: its sources

The agent fetches from public sources, and its settings name no other (a mirror, CA file or proxy
setting is refused as unknown):

| What | Public source |
|---|---|
| Model weights for vLLM and whisper.cpp | the model hub, `https://huggingface.co` |
| The locked sets that install vLLM, and whisper.cpp's `cmake` | PyPI, `https://pypi.org/simple` |
| Ollama's and whisper.cpp's releases, and whisper.cpp's source | GitHub's API, `https://api.github.com` |
| Ollama's models | Ollama's registry |

Every wheel of a locked set is checked against a digest GPM's release recorded and the agent
carries (`--require-hashes`), an engine's files against the digests its release listing gives, and
a hub file against the sizes and digests the hub's listing gives. No verb carries a source: the
pool cannot point an agent anywhere.

Ollama's models can also be **placed on the disk**: copy an Ollama model store (`~/.ollama/models`,
or the agent's `models_path`) filled where there is internet. The agent finds the tags already there
and pulls nothing; it never deletes a model it did not fetch (D289).
