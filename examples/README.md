# Examples

Small, complete programs against a GPM pool. Each reads the pool's address and your app key from
the environment and waits for capacity like every `gpm-client` call. The ones built on
`PoolClient` also print which build and host answered; through the OpenAI client those facts are
in each response's `X-GPM-*` headers.

```sh
git clone https://github.com/tpinchasi/GPM-Lite.git && pip install ./GPM-Lite/client
export GPM_URL=http://127.0.0.1:8080  # the pool's root
export GPM_API_KEY=gpma_your_app_key  # an app key from the pool's operator — never an admin key
```

| File | What it shows |
|---|---|
| [`one_block.py`](one_block.py) | Rent a GPU, serve a model, chat with it and give it back, in one block — with a provisioning key (`GPM_PROVISIONING_KEY`) instead of an app key |
| [`ask_about_a_picture.py`](ask_about_a_picture.py) | A question about a picture, sent inline in a chat message |
| [`transcribe.py`](transcribe.py) | A recording turned into text — with timestamps if the build gives them |
| [`rerank.py`](rerank.py) | Documents ranked against a query, best first |
| [`openai_client.py`](openai_client.py) | The same through the official OpenAI client, with the pool's waiting underneath and the client's own retries off |
| [`pool-beyond-chat.yaml`](pool-beyond-chat.yaml) | For operators: the catalog and hosts these examples assume |
| [`pool-two-engines.yaml`](pool-two-engines.yaml) | For operators: a pool that rents Ollama and vLLM machines side by side ([docs/several-engines.md](../docs/several-engines.md)) |
| [`hosts-from-inventory.py`](hosts-from-inventory.py) | For operators: the `hosts:` section of a pool's file written from a data center's inventory ([docs/on-prem.md](../docs/on-prem.md)) |

```sh
python ask_about_a_picture.py receipt.jpg "What is the total?"
python transcribe.py voice-note.m4a --language de
python transcribe.py meeting.mp3 --timestamps
python rerank.py "How do I reset my password?" faq/*.txt
```

The model names are the ones in `pool-beyond-chat.yaml`; ask your operator for your pool's, or pass `--model`. What each model can do, and what happens when it cannot, is in
[docs/models-beyond-chat.md](../docs/models-beyond-chat.md).
