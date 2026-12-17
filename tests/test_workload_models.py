"""A workload's new host gets its models the fastest way the provider offers (D116,
workloads.md §6): a copy from a ready sibling, or the hub. A copy is a provider capability; a
provider without it is never asked. Against the fake provider, which offers it; nothing here
spends money."""

import asyncio
import dataclasses

import pytest
from gpm_server.providers import (
    FakeProvider,
    ProviderCapabilities,
    ProviderUnavailable,
    default_offer,
)
from test_workload_fleet import make_fleet, open_workload, run

CAPABLE = ProviderCapabilities(interruptible=True, same_machine_rebid=True, self_terminate=True,
                               reports_charges=True, copies=True)


def market(*, cheaper="m-0"):
    return [default_offer("o-0", "m-0", min_bid_hourly=0.10 if cheaper == "m-0" else 0.30, storage_per_gb_hourly=0.0003),
            default_offer("o-1", "m-1", min_bid_hourly=0.10 if cheaper == "m-1" else 0.30, storage_per_gb_hourly=0.0003)]


@pytest.fixture
def db(tmp_path):
    from gpm_server.db import Database

    database = Database(tmp_path / "gpm.sqlite3")
    yield database
    database.close()


def kinds(fleet):
    return [e["kind"] for e in fleet.events.recent(200)]


def test_a_model_volume_source_is_refused():
    """Models kept on a provider's volume between hosts are not in this core: naming the source is
    refused, not silently ignored."""
    from gpm_server.config import WorkloadsConfig

    for sources in (["volume", "sibling", "hub"], ["warm", "hub"]):
        with pytest.raises(ValueError):
            WorkloadsConfig.model_validate({"model_sources": sources})
    with pytest.raises(ValueError):
        WorkloadsConfig.model_validate({"keep_models_on_machine": True})


def test_a_providers_keep_models_setting_is_refused():
    from gpm_server.config import ProviderConnection

    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ProviderConnection.model_validate({"type": "runpod", "keep_models": True})


# --- a copy from a sibling ---


async def two_hosts(db, **script):
    provider = FakeProvider(offers=market(), capabilities=CAPABLE)
    for name, value in script.items():
        setattr(provider, name, value)
    fleet = make_fleet(db, provider)
    workload, _ = open_workload(fleet, hosts_at_start=2)
    await run(fleet, [workload])
    first, second = fleet.hosts_of("research")
    first.state = "ready"
    return fleet, provider, first, second


async def test_a_new_host_copies_its_models_from_a_ready_sibling(db):
    fleet, provider, first, second = await two_hosts(db)
    assert await fleet.models_from_sibling_pending(second) is True
    await asyncio.sleep(0)
    await second.copy_task
    assert await fleet.models_from_sibling_pending(second) is False
    assert second.models_source == "sibling"
    assert provider.copies == [(first.instance.instance_id, second.instance.instance_id, "/root/.ollama/models")]
    assert "models_copied" in kinds(fleet)


async def test_a_copy_that_fails_falls_through_to_the_hub(db):
    fleet, provider, _, second = await two_hosts(db, copy_fails=True)
    assert await fleet.models_from_sibling_pending(second) is True
    with pytest.raises(ProviderUnavailable):
        await second.copy_task
    assert await fleet.models_from_sibling_pending(second) is False
    assert second.models_source == "hub" and second.copy_state == "failed"
    assert "models_copy_failed" in kinds(fleet)


async def test_a_copy_to_a_host_that_goes_is_cancelled(db):
    fleet, provider, _, second = await two_hosts(db, copy_delay_s=5.0)
    assert await fleet.models_from_sibling_pending(second) is True
    await fleet.destroy(second, "given up")
    await asyncio.sleep(0)
    assert second.copy_task.cancelled()


async def test_without_a_ready_sibling_nothing_is_copied(db):
    fleet, provider, first, second = await two_hosts(db)
    first.state = "preparing"
    assert await fleet.models_from_sibling_pending(second) is False
    assert provider.copies == [] and second.copy_state == "none"


async def test_the_shared_workload_never_copies(db):
    provider = FakeProvider(offers=market(), capabilities=CAPABLE)
    fleet = make_fleet(db, provider)
    fleet.leases.open(workers=4, max_hours=4, max_spend=2.0, allow_rent=True)
    await run(fleet, [], passes=2)
    (host,) = fleet.hosts_of(None)
    assert await fleet.models_from_sibling_pending(host) is False
    assert provider.copies == []


async def test_a_copy_that_runs_out_of_time_gives_the_host_up(db):
    """Not waited for, and not known to have stopped: a fetch into the same place could race it."""
    fleet, provider, _, second = await two_hosts(db, copy_delay_s=5.0)
    fleet.config.workloads.copy_timeout_s = 0.05
    assert await fleet.models_from_sibling_pending(second) is True
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        await second.copy_task
    assert await fleet.models_from_sibling_pending(second) is True, "nothing to fetch on this host"
    assert second.released and second.instance.instance_id not in provider.instances
    assert "models_copy_failed" in kinds(fleet)


def test_a_copy_timeout_must_leave_time_to_fetch():
    from gpm_server.config import PoolConfig
    from test_workload_fleet import make_fleet as _  # noqa: F401 - same config shape

    with pytest.raises(ValueError, match="copy_timeout_s"):
        PoolConfig.model_validate({
            "pool": {"name": "t", "model_set": ["m"]}, "auth": {"app_keys": ["k"]},
            "rented": {"provider": "fake", "engine": "ollama", "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 1.0},
                       "teardown": {"max_preparing_minutes": 30}},
            "workloads": {"copy_timeout_s": 1200},
        })


# --- the reviews' findings ---


async def test_two_hosts_of_one_gpu_class_are_rented_where_an_id_names_a_class(db):
    # RunPod: an offer is a GPU type in a cloud, not a machine (the code review's finding).
    classes = dataclasses.replace(CAPABLE, machine_ids_are_machines=False)
    provider = FakeProvider(offers=[market()[0]], capabilities=classes)
    fleet = make_fleet(db, provider)
    workload, _ = open_workload(fleet, hosts_at_start=2)
    await run(fleet, [workload])
    assert [h.offer.machine_id for h in fleet.hosts_of("research")] == ["m-0", "m-0"]


async def test_a_host_whose_address_comes_after_its_creation_is_reached_when_it_does(db):
    # Found live on RunPod: a pod's SSH address appears a little after it is created.
    from gpm_server.providers.base import ConnectionInfo

    provider = FakeProvider(offers=market())
    fleet = make_fleet(db, provider)
    real = provider.connection
    placed = {"yet": False}

    async def later(instance):
        return await real(instance) if placed["yet"] else ConnectionInfo()

    provider.connection = later
    workload, _ = open_workload(fleet, hosts_at_start=1)
    await run(fleet, [workload])
    (host,) = fleet.hosts_of("research")
    assert host.dial_url is None, "no address yet"
    placed["yet"] = True
    await run(fleet, [workload])
    assert host.dial_url is not None and "host_reachable" in kinds(fleet)
