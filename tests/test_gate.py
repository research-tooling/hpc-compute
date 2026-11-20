"""The probe gate: a section is granted only when its last attempt is far enough in the past."""

import dataclasses
import math
from datetime import datetime, timedelta, timezone

import pytest

from compute import config, gate
from compute.gate import Policy
from compute.model import BUDGET, GPUS, JOBS, NODES, Kind, SectionStatus, ServerSnapshot

NOW = datetime(2026, 10, 12, 12, 0, 0, tzinfo=timezone.utc)
ALL = {JOBS, NODES, BUDGET, GPUS}

VALE = config.ClusterConfig(name="vale", node_overview=[])
ELM = config.ClusterConfig(name="elm", kind=Kind.BOX)
#: A section attempted once is never due again.
NEVER_AGAIN = Policy(dict.fromkeys(ALL, math.inf))


def _row(cfg, **ages_s):
    """A row whose named sections were last attempted that many seconds ago, and failed: only the
    attempt time may matter to the gate."""
    statuses = {
        section: SectionStatus(last_attempt_at=NOW - timedelta(seconds=age_s), error="exit 255")
        for section, age_s in ages_s.items()
    }
    return ServerSnapshot(name=cfg.name, kind=cfg.kind, section_status=statuses)


#: (case, cfg, attempt ages, requested, policy) -> (granted, held)
CASES = [
    ("no row at all", VALE, None, ALL, Policy.general(), {JOBS, NODES, BUDGET}, set()),
    (
        "general: inside the interval",
        VALE,
        dict(jobs=45, nodes=45, budget=45),
        ALL,
        Policy.general(),
        set(),
        {JOBS, NODES, BUDGET},
    ),
    (
        "general: queue due, budget not",
        VALE,
        dict(jobs=60, nodes=60, budget=779),
        ALL,
        Policy.general(),
        {JOBS, NODES},
        {BUDGET},
    ),
    ("general: budget due at 780 s", VALE, dict(jobs=10, nodes=10, budget=780), ALL, Policy.general(), {BUDGET}, {JOBS, NODES}),
    ("a section never asked for is due", VALE, dict(jobs=10), ALL, Policy.general(), {NODES, BUDGET}, {JOBS}),
    ("only what was requested", VALE, dict(jobs=600, nodes=600, budget=9999), {JOBS}, Policy.general(), {JOBS}, set()),
    ("explicit budget: the 20 s floor", VALE, dict(budget=20), {BUDGET}, Policy.explicit({BUDGET}), {BUDGET}, set()),
    ("explicit budget: under the floor", VALE, dict(budget=19), {BUDGET}, Policy.explicit({BUDGET}), set(), {BUDGET}),
    ("max-age 300", VALE, dict(jobs=299, nodes=300, budget=301), ALL, Policy.max_age(300), {NODES, BUDGET}, {JOBS}),
    ("max-age 0 is the floor", VALE, dict(jobs=29, nodes=30, budget=20), ALL, Policy.max_age(0), {NODES, BUDGET}, {JOBS}),
    ("force is the floor too", VALE, dict(jobs=29, nodes=30, budget=19), ALL, Policy(force=True), {NODES}, {JOBS, BUDGET}),
    (
        "an infinite interval never asks again",
        VALE,
        dict(jobs=1e9, nodes=1e9, budget=1e9),
        ALL,
        NEVER_AGAIN,
        set(),
        {JOBS, NODES, BUDGET},
    ),
    ("clock stepped back", VALE, dict(jobs=-3600, nodes=-1, budget=-1), ALL, Policy.general(), {JOBS, NODES, BUDGET}, set()),
    ("box: 10 s", ELM, dict(jobs=10, gpus=10, budget=10), ALL, Policy.general(), {JOBS, GPUS}, {BUDGET}),
    ("box: inside 10 s", ELM, dict(jobs=9, gpus=9, budget=9), ALL, Policy.max_age(0), set(), {JOBS, GPUS, BUDGET}),
    ("box: gpus attempted, jobs asked", ELM, dict(gpus=5), {JOBS}, Policy.general(), set(), {JOBS}),
    ("box: one stamp for the pair", ELM, dict(jobs=300, gpus=5), {JOBS, GPUS}, Policy.general(), set(), {JOBS, GPUS}),
]


@pytest.mark.parametrize(
    ("cfg", "ages_s", "requested", "policy", "granted", "held"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_decide_grants_a_section_only_when_its_last_attempt_is_old_enough(cfg, ages_s, requested, policy, granted, held):
    row = None if ages_s is None else _row(cfg, **ages_s)
    decision = gate.decide(cfg, row, requested, NOW, policy)
    assert decision.probe == granted
    assert set(decision.held) == held
    assert all(0 < wait_s for wait_s in decision.held.values())


def test_next_due_is_the_last_attempt_plus_the_interval():
    row = _row(VALE, jobs=45, budget=45)
    assert gate.next_due(VALE, row, JOBS, Policy.general(), NOW) == NOW.timestamp() + 15
    assert gate.next_due(VALE, row, BUDGET, Policy.general(), NOW) == NOW.timestamp() + 735
    assert gate.next_due(VALE, row, NODES, Policy.general(), NOW) == NOW.timestamp()  # never attempted
    assert gate.next_due(VALE, row, JOBS, NEVER_AGAIN, NOW) == math.inf
    legacy = dataclasses.replace(row, section_status=None)  # a schema-2 row: nothing known, so due
    assert gate.next_due(VALE, legacy, JOBS, Policy.general(), NOW) == NOW.timestamp()


def test_a_cluster_file_can_override_the_floors_and_intervals():
    cfg = config.parse_cluster(
        {"probe_min_interval": 120, "probe_interval": 300, "budget_min_interval": 60, "budget_interval": 3600}, stem="slow"
    )
    assert cfg.ignored_keys == []
    assert (gate.floor(cfg, JOBS), gate.interval(cfg, JOBS, Policy.general())) == (120, 300)
    assert (gate.floor(cfg, BUDGET), gate.interval(cfg, BUDGET, Policy.general())) == (60, 3600)
    assert gate.interval(cfg, JOBS, Policy.max_age(0)) == 120  # no flag gets under the floor


def _failed(cfg, kind, failures, age_s):
    """A row whose connection failed ``failures`` times in a row, the last time ``age_s`` seconds ago."""
    stamp = NOW - timedelta(seconds=age_s)
    statuses = {JOBS: SectionStatus(last_attempt_at=stamp, error="exit 255")}
    link = SectionStatus(last_attempt_at=stamp, error="exit 255", failures=failures, failure_kind=kind)
    return ServerSnapshot(name=cfg.name, kind=cfg.kind, section_status=statuses, link=link)


@pytest.mark.parametrize(
    ("kind", "failures", "hold_s"),
    [
        ("auth", 1, 900),
        ("auth", 2, 1800),
        ("auth", 3, 3600),
        ("auth", 9, 3600),
        ("transport", 1, 60),
        ("transport", 2, 120),
        ("timeout", 3, 240),
        ("timeout", 4, 300),
        ("transport", 9, 300),
    ],
)
def test_a_failed_connection_holds_every_section_longer_after_each_failure(kind, failures, hold_s):
    inside = gate.decide(VALE, _failed(VALE, kind, failures, hold_s - 1), ALL, NOW, Policy.general())
    assert inside.probe == set() and inside.held == {JOBS: 1, NODES: 1, BUDGET: 1}  # sections never asked are held too
    assert gate.decide(VALE, _failed(VALE, kind, failures, hold_s), ALL, NOW, Policy.general()).probe == {JOBS, NODES, BUDGET}
    assert gate.next_due(VALE, _failed(VALE, kind, failures, 0), BUDGET, Policy.general(), NOW) == NOW.timestamp() + hold_s


def test_only_bypass_backoff_skips_the_hold_and_it_still_waits_the_floor():
    denied = _failed(VALE, "auth", 3, 31)
    for policy in (Policy.general(), Policy.explicit({BUDGET}), Policy.max_age(0), Policy(force=True)):
        assert gate.decide(VALE, denied, ALL, NOW, policy).probe == set()
    manual = Policy(bypass_backoff=True)
    assert gate.decide(VALE, denied, ALL, NOW, manual).probe == {NODES, BUDGET}  # jobs: 31 s into its 60 s interval
    assert gate.decide(VALE, _failed(VALE, "auth", 3, 29), ALL, NOW, Policy(force=True, bypass_backoff=True)).held[JOBS] == 1


def test_a_recovered_connection_a_parse_failure_and_a_silent_box_are_not_held():
    recovered = _failed(VALE, None, 0, 61)
    assert gate.decide(VALE, recovered, {JOBS}, NOW, Policy.general()).probe == {JOBS}
    unparsed = _failed(VALE, "parse", 5, 61)
    assert gate.decide(VALE, unparsed, {JOBS}, NOW, Policy.general()).probe == {JOBS}
    assert gate.decide(ELM, _failed(ELM, "transport", 4, 11), {JOBS}, NOW, Policy.general()).probe == {JOBS, GPUS}
    assert gate.decide(ELM, _failed(ELM, "auth", 1, 11), {JOBS}, NOW, Policy.general()).probe == set()


def test_a_lapsed_precheck_grants_nothing_and_a_valid_one_releases_only_the_first_denial():
    due = _row(VALE, jobs=600, nodes=600, budget=9999)
    lapsed = gate.decide(VALE, due, ALL, NOW, Policy.general(), "lapsed")
    assert lapsed.lapsed and lapsed.probe == set()
    assert lapsed.held == dict.fromkeys((JOBS, NODES, BUDGET), gate.AUTH_RECHECK_S)
    named_policy = Policy(bypass_backoff=True, override_lapsed=True)
    named = gate.decide(VALE, due, ALL, NOW, named_policy, "lapsed")  # `hpc vale`: the way past a wrong precheck
    assert named.probe == {JOBS, NODES, BUDGET} and not named.lapsed
    refresh_key = gate.decide(VALE, due, ALL, NOW, Policy(force=True, bypass_backoff=True), "lapsed")  # `r` in the watch
    assert refresh_key.lapsed and refresh_key.probe == set()

    once, twice = _failed(VALE, "auth", 1, 61), _failed(VALE, "auth", 2, 61)
    assert gate.decide(VALE, once, ALL, NOW, Policy.general(), "unknown").probe == set()
    assert gate.decide(VALE, once, ALL, NOW, Policy.general(), "valid").probe == {JOBS, NODES, BUDGET}
    assert gate.decide(VALE, twice, ALL, NOW, Policy.general(), "valid").probe == set()  # it was wrong once already
    assert gate.decide(VALE, _failed(VALE, "auth", 1, 59), {JOBS}, NOW, Policy.general(), "valid").probe == set()  # the interval
    assert gate.decide(VALE, _failed(VALE, "transport", 2, 61), ALL, NOW, Policy.general(), "valid").probe == set()


def test_a_login_written_after_the_last_denial_releases_a_hold_of_any_length():
    """A socket or certificate written after the last denial releases the hold, however many denials
    came before it; one written before it does not."""
    often = _failed(VALE, "auth", 9, 61)  # last denied 61 s ago, held for 3600 s
    denied_at = (NOW - timedelta(seconds=61)).timestamp()

    def granted(auth, since):
        return gate.decide(VALE, often, ALL, NOW, Policy.general(), auth, since).probe

    assert granted("valid", None) == set()
    assert granted("valid", denied_at - 1) == set()  # the site has already refused this one
    assert granted("valid", denied_at) == set()
    assert granted("valid", denied_at + 1) == {JOBS, NODES, BUDGET}
    assert granted("unknown", denied_at + 1) == set()  # only a login the precheck calls valid
    again = _failed(VALE, "auth", 10, 59)  # ... and denied once more, 2 s after it was written
    assert gate.decide(VALE, again, ALL, NOW, Policy.general(), "valid", denied_at + 1).probe == set()
    moved = _failed(VALE, "transport", 4, 61)
    assert gate.decide(VALE, moved, ALL, NOW, Policy.general(), "valid", denied_at + 1).probe == set()
