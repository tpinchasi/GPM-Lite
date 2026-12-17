"""`wait_until="serving"` right after a create: the router learns of a new workload at its next
read of the pool's tables, so `404 no_such_workload` is waited through for a bounded grace from the
start of the wait — and a workload that does not exist still fails fast. A fake clock: nothing
here sleeps."""

import pytest
from gpm_client import workloads
from gpm_client.errors import PoolRequestError
from gpm_client.workloads import UNKNOWN_GRACE_S, Workload


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(workloads.time, "monotonic", fake.monotonic)
    monkeypatch.setattr(workloads.time, "sleep", fake.sleep)
    return fake


class Answers:
    """The pool's answers to `GET /pool/provisioning/workloads/{name}`, in turn; the last repeats."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = 0

    def _get(self, path):
        self.asked += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def workload(provisioner):
    return Workload(provisioner, "w-1", "gpmw_test", {"workload": "w-1", "model": "m"}, client=None)


def unknown(reason="no_such_workload"):
    return PoolRequestError(404, reason, "no workload of this key by that name")


def test_a_workload_not_yet_known_to_the_router_is_waited_for(clock):
    pool = Answers(unknown(), unknown(), {"state": "starting"}, {"state": "serving"})
    workload(pool).wait_until_serving(timeout_s=600, poll_s=5)
    assert pool.asked == 4
    assert clock.now - 1000.0 < UNKNOWN_GRACE_S


def test_one_never_known_fails_once_the_grace_is_over_not_at_the_deadline(clock):
    pool = Answers(unknown())
    with pytest.raises(PoolRequestError) as raised:
        workload(pool).wait_until_serving(timeout_s=1800, poll_s=5)
    assert raised.value.status_code == 404
    assert UNKNOWN_GRACE_S <= clock.now - 1000.0 < UNKNOWN_GRACE_S + 5, "the grace, not the 30-minute wait"


def test_a_404_for_another_reason_is_not_waited_through(clock):
    with pytest.raises(PoolRequestError):
        workload(Answers(unknown(reason="not_found"))).wait_until_serving(timeout_s=600, poll_s=5)
    assert clock.slept == []


def test_any_other_refusal_is_not_waited_through(clock):
    with pytest.raises(PoolRequestError):
        workload(Answers(PoolRequestError(403, "forbidden", "no"))).wait_until_serving(timeout_s=600, poll_s=5)
    assert clock.slept == []


def test_a_known_workload_that_is_slow_still_waits_to_its_deadline(clock):
    pool = Answers(unknown(), {"state": "starting"})
    with pytest.raises(workloads.PoolError, match="not serving within 120s"):
        workload(pool).wait_until_serving(timeout_s=120, poll_s=5)
    assert clock.now - 1000.0 >= 120
