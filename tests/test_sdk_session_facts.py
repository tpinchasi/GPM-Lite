"""The SDK's side of sessions (D244), and how it reads a refusal."""


from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_client import PoolClient

MODEL = "m1"


def test_the_facts_of_an_answer_say_whether_the_sessions_own_machine_answered():
    with pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=2)], model_set=[MODEL]) as pool:
        with PoolClient(pool.url, api_key=APP_KEY, api="openai") as client:
            said = [{"role": "user", "content": "hi"}]
            assert client.chat(MODEL, said, session_id="talk-a").affinity == "new"
            assert client.chat(MODEL, said, session_id="talk-a").affinity == "kept"
            assert client.chat(MODEL, said).affinity is None, "no session named: no host of its own"


def test_an_engines_own_refusal_is_read_as_its_reason_and_its_words():
    import httpx
    from gpm_client.transport import _parse_503, _parse_error

    engines = httpx.Response(503, json={"error": {"message": "does_not_fit: needs 33 GB", "type": "does_not_fit"}})
    assert _parse_503(engines) == ("does_not_fit", None, "does_not_fit: needs 33 GB")
    pools = httpx.Response(503, json={"error": "no_capacity", "reason": "no_lease", "detail": "nothing serves it", "retry_after_s": 30})
    assert _parse_503(pools) == ("no_lease", 30, "nothing serves it")
    assert _parse_error(httpx.Response(400, json={"error": {"message": "this build takes no reference pictures", "type": "bad_input"}})) \
        == ("bad_input", "this build takes no reference pictures")
    assert _parse_error(httpx.Response(400, json={"error": "bad_request", "reason": "invalid_field", "detail": "x"})) == ("invalid_field", "x")
    assert _parse_error(httpx.Response(400, json=["not", "an", "object"])) == (None, None)


def test_an_older_pools_answer_says_no_affinity():
    import httpx
    from gpm_client.client import _facts

    assert _facts(httpx.Response(200, headers={"X-GPM-Host": "box"}))["affinity"] is None
