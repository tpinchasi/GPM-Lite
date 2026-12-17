"""Three console places a pool that rents several engines needed (D211; docs/several-engines.md §2).

- the pool's SSH key (`rented.ssh_key`, D210) is set on the Providers screen through
  `PATCH /pool/config/rented`, with the plan saying what it changes or why it is refused;
- the model hub's read-only token is typed in on the Models screen; `GET /pool/models/hub-credential`
  says whether it is saved, never the token;
- the Profiles screen shows its plan (`PATCH /pool/config/engine` with `plan_only`) before it writes.

Against the fake provider and a fake hub; nothing here rents or spends. The browser tests are
skipped without a browser.
"""

import json

import httpx
import pytest
import yaml
from fakes.browser import a_browser, open_page
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_server.config import load_config
from gpm_server.db import Database
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.control import create_control_app
from test_pool_key_required import _install_keyless_plugin, _with_connection, a_key
from test_provider_credentials import AUTH, pool  # noqa: F401 - the fixture

ADMIN_KEY = "gpmx_console_test"
HEADERS = {"Authorization": f"Bearer {ADMIN_KEY}"}
#: A pool that rents by profiles, with the operator's comments where an edit lands.
RENTING = f"""# the operator's own file
pool: {{name: gaps, model_set: [chatter], probe_interval_s: 3600}}
auth: {{admin_keys: [{ADMIN_KEY}], app_keys: [gpma_console_test]}}
hosts: []
limits: {{max_rented_hosts: 2, max_hourly_burn: 2.0}}
rented:
  provider: fake
  engine: ollama
  offer_policy: {{min_disk_gb: 20, max_all_in_hourly: 0.60}}
  model_profiles:
    # machines for chat
    chat: [chatter]   # the chat model
  rent_profiles: [chat]   # what the pool rents as
"""


def _serve(tmp_path, text):
    path = tmp_path / "pool.yaml"
    path.write_text(text + f"request_log: {tmp_path / 'gpm.sqlite3'}\n")
    loop, database = BackgroundLoop(), Database(tmp_path / "gpm.sqlite3")
    supervisor = Supervisor(load_config(path), database, config_path=str(path))
    server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)
    api = httpx.Client(base_url=server.base_url, timeout=30, headers=HEADERS)

    def stop():
        api.close()
        server.stop()
        loop.stop()
        database.close()
    return (supervisor, api, path, server.base_url), stop


@pytest.fixture
def renting(tmp_path):
    served, stop = _serve(tmp_path, RENTING)
    try:
        yield served
    finally:
        stop()


@pytest.fixture
def make_pool(tmp_path):
    stops = []

    def make(text):
        place = tmp_path / f"pool-{len(stops)}"
        place.mkdir()
        served, stop = _serve(place, text)
        stops.append(stop)
        return served
    yield make
    for stop in stops:
        stop()


# --- 2. the pool's SSH key, on the Providers screen ---


def test_the_pools_ssh_key_is_shown_set_and_removed_through_the_plan_never_its_contents(pool, monkeypatch, tmp_path):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_keyless_plugin(monkeypatch, supervisor, market)
    shown = httpx.get(f"{base}/pool/providers", headers=AUTH).json()["pool_ssh_key"]
    assert shown == {"path": None, "problem": "rented.ssh_key is not set", "needed_by": [], "needed_by_off": []}

    key = a_key(tmp_path)
    before = path.read_text()
    plan = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": key, "plan_only": True})
    assert plan.status_code == 200, plan.text
    assert [c["detail"] for c in plan.json()["changes"]] == [f"rented.ssh_key is set to {key!r}"]
    assert path.read_text() == before, "a plan writes nothing"

    saved = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": key})
    assert saved.status_code == 200, saved.text
    assert yaml.safe_load(path.read_text())["rented"]["ssh_key"] == key
    assert "# the old shape" in path.read_text(), "the operator's comment is kept"
    assert supervisor.config.rented.ssh_key == key

    # A connection that needs it, turned on: the screen says so, and removing the key is refused (D210).
    plain, version = supervisor.store.read()
    on = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": _with_connection(plain), "version": version})
    assert on.status_code == 200, on.text
    shown = httpx.get(f"{base}/pool/providers", headers=AUTH)
    assert shown.json()["pool_ssh_key"] == {"path": key, "problem": None, "needed_by": ["nokeys"], "needed_by_off": []}
    for answer in (shown, plan, saved):
        assert "not a real key" not in answer.text and "AAAAnotarealkey" not in answer.text, "never the key itself"

    preview = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": None, "plan_only": True})
    refused = [c["refused"] for c in preview.json()["changes"] if c["refused"]]
    assert refused and "rented.ssh_key" in refused[0] and "D210" in refused[0]
    removed = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": ""})
    assert removed.status_code == 409 and removed.json()["error"] == "change_refused", removed.text
    assert supervisor.config.rented.ssh_key == key, "nothing written"

    # Turned off, it is still listed, as off: nothing needs the key now.
    plain, version = supervisor.store.read()
    off = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": plain.replace("{ type: nokeys }", "{ type: nokeys, enabled: false }"),
                                                               "version": version})
    assert off.status_code == 200, off.text
    shown = httpx.get(f"{base}/pool/providers", headers=AUTH).json()["pool_ssh_key"]
    assert (shown["needed_by"], shown["needed_by_off"]) == ([], ["nokeys"])

    # A key whose .pub went missing is said, with what the pool cannot do.
    (tmp_path / "pool_key.pub").unlink()
    assert ".pub is not there" in httpx.get(f"{base}/pool/providers", headers=AUTH).json()["pool_ssh_key"]["problem"]


def test_the_pools_ssh_key_is_removed_from_the_file_where_nothing_needs_it(pool, tmp_path):  # noqa: F811
    supervisor, market, base, path, database = pool
    key = a_key(tmp_path)
    assert httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": key}).status_code == 200
    removed = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": None})
    assert removed.status_code == 200, removed.text
    assert "ssh_key:" not in path.read_text() and supervisor.config.rented.ssh_key is None


@pytest.mark.parametrize("value", [42, ["~/.ssh/key"], "~/.ssh/key #x", "~/.ssh/a\nkey: b", "x" * 1025])
def test_an_ssh_key_that_is_not_one_plain_path_is_refused(pool, value):  # noqa: F811
    supervisor, market, base, path, database = pool
    before = path.read_text()
    refused = httpx.patch(f"{base}/pool/config/rented", headers=AUTH, json={"ssh_key": value})
    assert refused.status_code == 400 and refused.json()["error"] == "bad_ssh_key", refused.text
    assert path.read_text() == before


# --- 3. the model hub's tokens ---


READ_TOKEN, WRITE_TOKEN = "hf_test_read_token", "hf_test_write_token"


def fake_hub() -> httpx.MockTransport:
    """The hub's whoami, as the pool asks it: a read token that cannot write and a write token."""

    async def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/whoami-v2":
            return httpx.Response(404)
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if token not in (READ_TOKEN, WRITE_TOKEN):
            return httpx.Response(401, json={"error": "Invalid credentials"})
        return httpx.Response(200, json={"name": "operator", "auth": {"accessToken": {"role": token.split("_")[2]}}})
    return httpx.MockTransport(answer)


def test_the_hub_tokens_are_said_saved_or_not_and_never_answered_back(renting):
    supervisor, api, path, _ = renting
    supervisor._hub_transport = fake_hub()
    none = api.get("/pool/models/hub-credential").json()
    assert none["read"] == {"saved": False, "set_at": None, "for_this_hub": False}
    assert "write" not in none
    assert none["secure_transport"] is True, "the test client is on the pool's own machine"

    assert api.put("/pool/models/hub-credential", json={"read_token": READ_TOKEN}).status_code == 200
    said = api.get("/pool/models/hub-credential")
    assert said.json()["read"]["saved"] and said.json()["read"]["for_this_hub"]
    # A token that can write is never kept: a rented machine would carry it.
    refused = api.put("/pool/models/hub-credential", json={"read_token": WRITE_TOKEN})
    assert refused.status_code == 400 and "can write" in refused.json()["detail"]

    assert api.delete("/pool/models/hub-credential", params={"role": "both"}).status_code == 400
    assert api.delete("/pool/models/hub-credential", params={"role": "read"}).json() == {"removed": ["read"]}
    after = api.get("/pool/models/hub-credential")
    assert not after.json()["read"]["saved"]
    assert api.delete("/pool/models/hub-credential").json() == {"removed": []}

    events = json.dumps(supervisor.events.recent(50))
    assert "hub_credential_removed" in events
    for seen in (said.text, after.text, events, path.read_text()):
        assert READ_TOKEN not in seen and WRITE_TOKEN not in seen


def test_a_hub_token_is_refused_over_plain_http_from_another_machine_and_never_echoed(renting):
    import asyncio

    supervisor, api, path, _ = renting
    supervisor._hub_transport = fake_hub()
    transport = httpx.ASGITransport(app=create_control_app(supervisor, supervisor.config), client=("203.0.113.9", 40000))

    async def ask(method, body=None):
        async with httpx.AsyncClient(transport=transport, base_url="http://pool.example") as client:
            return await client.request(method, "/pool/models/hub-credential", headers=HEADERS, json=body)

    refused = asyncio.run(ask("PUT", {"read_token": READ_TOKEN}))
    assert refused.status_code == 403 and refused.json()["error"] == "insecure_transport"
    assert READ_TOKEN not in refused.text
    assert asyncio.run(ask("GET")).json()["secure_transport"] is False, "what the console disables its fields by"
    assert not api.get("/pool/models/hub-credential").json()["read"]["saved"]


# --- 4. the Profiles screen's plan ---


def test_the_profiles_save_answers_its_plan_first_and_writes_nothing(renting):
    supervisor, api, path, _ = renting
    before = path.read_text()
    body = {"rented_engine": "ollama", "profiles": {"chat": {"chatter": "chatter"}, "spare": {"chatter": "chatter"}},
            "rent": ["chat", "spare"]}
    plan = api.patch("/pool/config/engine", json={**body, "plan_only": True})
    assert plan.status_code == 200, plan.text
    said = [c["detail"] for c in plan.json()["changes"]]
    assert any("rented.rent_profiles" in d for d in said), said
    assert path.read_text() == before and supervisor.config.rented.rent_profiles == ["chat"]
    saved = api.patch("/pool/config/engine", json=body)
    assert saved.status_code == 200 and [c["detail"] for c in saved.json()["changes"]] == said, "the plan is what saving does"
    assert supervisor.config.rented.rent_profiles == ["chat", "spare"]

    # What the file refuses is said as it is on a save: in words, nothing written.
    refused = api.patch("/pool/config/engine", json={**body, "rent": ["chat"], "plan_only": True,
                                                     "profiles": {"chat": {"chatter": "chatter"}, "lonely": {"nothing": "nothing"}}})
    assert refused.status_code == 400 and refused.json()["error"] == "invalid_config"


def test_a_loosening_change_is_marked_in_the_plan_for_the_console_to_ask_it_typed_again(renting):
    supervisor, api, path, _ = renting
    plan = api.patch("/pool/config/rented", json={"offer_policy": {"max_all_in_hourly": 0.9}, "plan_only": True}).json()["changes"]
    loosening = [c for c in plan if c["requires_retype"]]
    assert loosening and float(loosening[0]["value"]) == 0.9
    assert supervisor.config.rented.offer_policy.max_all_in_hourly == 0.60


# --- the console, in a real browser ---


def _sign_in(page, admin_key=ADMIN_KEY):
    page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
    page.js(f"document.getElementById('key-input').value = {json.dumps(admin_key)};"
            "document.getElementById('key-form').requestSubmit(); true")


PAGE = r"""
window.__panel = (title) => [...document.querySelectorAll(".panel")].find((p) => (p.querySelector("h2") || {}).textContent === title);
window.__button = (scope, text) => [...scope.querySelectorAll("button")].find((b) => b.textContent === text);
window.__type = (node, value) => { node.value = value; node.dispatchEvent(new Event("input")); return true; };
window.__confirm = () => document.getElementById("confirm-dialog");
true;
"""


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_the_models_screen_takes_the_hub_token(renting):
    supervisor, api, path, url = renting
    supervisor._hub_transport = fake_hub()
    with open_page(f"{url}/ui/#models") as page:
        _sign_in(page)
        page.js(PAGE)
        page.until("!!__panel('Model hub tokens')", within=30, what="the Models screen")

        # The hub's read-only token: typed into its dialog, saved, said as saved — never shown again.
        page.until("!!__button(__panel('Model hub tokens'), 'Type in')", within=30, what="the tokens' state")
        page.js("__button(__panel('Model hub tokens').querySelector('[data-hub-token=read]'), 'Type in').click(); true")
        page.until("(document.getElementById('provider-dialog') || {}).open === true", within=10, what="the token dialog")
        page.js(f"const i = document.querySelector('#provider-dialog input[data-secret]'); i.value = {json.dumps(READ_TOKEN)};"
                "i.dispatchEvent(new Event('input')); document.querySelector('#provider-dialog button[type=submit]').click(); true")
        page.until("!document.getElementById('provider-dialog').open", within=30, what="the token saved")
        page.until("__panel('Model hub tokens').querySelector('[data-hub-token=read]').innerText.includes('saved')",
                   within=30, what="the read token said as saved")
        assert READ_TOKEN not in page.js("document.documentElement.outerHTML")
        assert supervisor.hub_read_token() == READ_TOKEN

        # Removed, after a confirmation.
        page.js("__button(__panel('Model hub tokens').querySelector('[data-hub-token=read]'), 'Remove').click(); true")
        page.until("__confirm().open", within=10, what="the confirmation")
        page.js("document.getElementById('confirm-ok').click(); true")
        page.until("__panel('Model hub tokens').querySelector('[data-hub-token=read]').innerText.includes('not saved')",
                   within=30, what="the token removed")
        assert supervisor.hub_read_token() is None


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_the_providers_screen_sets_the_pools_ssh_key_after_showing_its_plan(pool, tmp_path):  # noqa: F811
    supervisor, market, base, path, database = pool
    key = a_key(tmp_path)
    with open_page(f"{base}/ui/#providers") as page:
        _sign_in(page, AUTH["Authorization"].removeprefix("Bearer "))
        page.js(PAGE)
        page.until("!!__panel(\"The pool's SSH key\")", within=30, what="the SSH key panel")
        panel = "__panel(\"The pool's SSH key\")"
        assert "not set" in page.js(f"{panel}.innerText")
        page.js(f"__type(document.getElementById('pool-ssh-key'), {json.dumps(key)}); __button({panel}, 'Save key path').click(); true")
        page.until("__confirm().open", within=30, what="the plan")
        assert f"rented.ssh_key is set to '{key}'" in page.js("__confirm().querySelector('.plan').innerText")
        assert "ssh_key:" not in path.read_text()
        page.js("document.getElementById('confirm-ok').click(); true")
        page.until(f"{panel}.innerText.includes('the key and its .pub are there')", within=30, what="the key shown usable")
    assert yaml.safe_load(path.read_text())["rented"]["ssh_key"] == key


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_a_profiles_save_cancelled_at_its_plan_writes_nothing(renting):
    from test_console_engine_editor import HELPERS

    supervisor, api, path, url = renting
    before = path.read_text()
    with open_page(f"{url}/ui/#rented/engine") as page:
        _sign_in(page)
        page.js(HELPERS)
        page.js(PAGE)
        page.until("!!__editor()", within=30, what="the Profiles tab")
        page.js("__click('Save to configuration')")
        page.until("__confirm().open", within=30, what="the plan")
        assert page.js("__plan()").startswith("Saving it will:")
        page.js("__button(__confirm(), 'Cancel').click(); true")
        page.until("__note().includes('not saved: cancelled')", within=30, what="the cancel said")
    assert path.read_text() == before


@pytest.mark.skipif(a_browser() is None, reason="no browser here")
@pytest.mark.timeout(240)
def test_a_plan_that_loosens_a_limit_is_confirmed_by_typing_its_value_in_the_same_dialog(renting):
    """The plan and the retype in one dialog; the save carries the typed value and the plan's version."""
    supervisor, api, path, url = renting
    with open_page(f"{url}/ui/#models") as page:
        _sign_in(page)
        page.js(PAGE)
        page.until("!!__panel('Model hub tokens')", within=30, what="the page")
        page.js("""window.__sent = []; window.__done = undefined;
            planThenSave(async (extra) => { __sent.push(extra); return extra.plan_only
                ? { version: "v1", changes: [{ detail: "the ceiling goes from $0.60/h to $0.90/h", requires_retype: true, value: "0.90" }] }
                : { version: "v2", changes: [] }; }, "Raise it?").then((d) => { window.__done = d; }); true""")
        page.until("__confirm().open", within=10, what="the plan")
        assert "the ceiling goes from $0.60/h to $0.90/h" in page.js("__confirm().querySelector('.plan').innerText")
        assert page.js("document.getElementById('confirm-ok').disabled") is True, "nothing typed yet"
        page.js("const i = document.getElementById('confirm-input'); i.value = '0.9'; i.dispatchEvent(new Event('input'));"
                "document.getElementById('confirm-ok').click(); true")
        page.until("window.__done !== undefined", within=10, what="the save")
        assert page.js("JSON.stringify(__sent)") == '[{"plan_only":true},{"plan_version":"v1","confirm":"0.90"}]'


