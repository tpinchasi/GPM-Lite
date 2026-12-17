"""Rent a GPU, serve a model on it, chat with it, give it back — in one block.

The operator grants this program a provisioning key once (`gpm provisioner create`, see the
README); the program then needs nothing else. Leaving the `with` block ends the workload and
releases its machine; if the program is killed, the workload still ends at its idle cutoff, and
never outlives its lease or spends past `max_spend`.

    export GPM_URL=http://127.0.0.1:8080          # the pool's router
    export GPM_PROVISIONING_KEY=gpmp_...           # from the pool's operator — never commit it
    python one_block.py [model]

The model must be one the key's grant names, and in the pool's catalog.
"""

import os
import sys

from gpm_client import WorkloadProvisioner

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma4:26b"

with WorkloadProvisioner(os.environ["GPM_URL"], os.environ["GPM_PROVISIONING_KEY"]) as gpm:
    with gpm.workload(MODEL, latency_s=30, parallel=4, hours=1, max_spend=3.00,
                      wait_until="serving") as w:
        reply = w.client.chat(MODEL, [{"role": "user", "content": "Hello from a rented GPU"}])
        print(reply.content)
        print(f"served by {reply.served_model} for workload {w.name}")
# Here the workload has ended and its machine is being released.
