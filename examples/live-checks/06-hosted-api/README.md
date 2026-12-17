# Requests to a hosted API on the shared pool

What it checks:
  - A model served by hosted APIs alone is answered there, says where it went (`X-GPM-Route`) and
    what it cost (`X-GPM-Cost-USD`), streamed or not.
  - The SDK's result carries the route.

Spends a few hundredths of a cent per answer at the hosted API's prices; refuses to start without
--spend-up-to, and stops before passing it.

| | |
|---|---|
| Spends | A few hundredths of a cent |
| Needs | a model served by hosted APIs alone |

```sh
python check.py --model claude-haiku --spend-up-to 0.05
```

Set the pool's addresses and keys first: see [the index](../README.md).
