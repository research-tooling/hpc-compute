"""Snapshot model tests: the JSON round-trip must be lossless with every enum and date populated."""

import json
from dataclasses import fields, is_dataclass
from datetime import date, datetime

import pytest

from compute import model
from compute.model import (
    Alert,
    Budget,
    BudgetKind,
    Capacity,
    EtaKind,
    FleetSnapshot,
    GpuCard,
    GpuProc,
    Kind,
    NodeRow,
    SectionStatus,
    ServerSnapshot,
    Severity,
    SlurmJob,
)

ALL_DATACLASSES = [GpuProc, GpuCard, SlurmJob, NodeRow, Budget, Capacity, Alert, SectionStatus, ServerSnapshot, FleetSnapshot]


def _fully_populated() -> FleetSnapshot:
    """A snapshot in which no field is left at its default, so the round-trip covers every type."""
    job = SlurmJob(
        job_id="123456",
        name="train",
        user="user1",
        account="acct1",
        partition="gpu",
        state="PENDING",
        nodes=2,
        gpus=8,
        cpus=96,
        nodelist="mel[2001-2002]",
        reason="Priority",
        elapsed_s=0,
        time_limit_s=7200,
        start_time=datetime(2026, 8, 5, 12, 30, 15),
        eta_kind=EtaKind.ESTIMATE,
        eta_s=1800,
        queue_rank=3,
        queue_depth=28,
        blocked=True,
        mine=False,
        severity=Severity.WARN,
    )
    node = NodeRow(
        node="granulite",
        partition="p_gres",
        state="MIXED",
        gpu_type="a100",
        gpus_total=4,
        gpus_used=3,
        cpus_total=192,
        cpus_used=48,
        mem_total_mib=2_000_000,
        mem_used_mib=512_000,
        users=["user1", "user2"],
        severity=Severity.INFO,
    )
    gpu = GpuCard(
        index=0,
        name="NVIDIA A100-PCIE-40GB",
        mem_used_mib=1024,
        mem_total_mib=40960,
        util_pct=97,
        procs=[
            GpuProc(pid=4242, user="user2", mem_mib=1024, command="python train.py", gpu_index=0, elapsed_s=3600, mine=False)
        ],
        severity=Severity.CRIT,
    )
    budget = Budget(
        kind=BudgetKind.QUOTA,
        grant="proj-1",
        account="acct1",
        used=12.5,
        limit=140.0,
        pool="cluster-b",
        free=4096.0,
        unit="node-h",
        frac=12.5 / 140.0,
        fairshare=0.42,
        ends=date(2027, 7, 31),
        days_left=360,
        grant_state="active",
        current=True,
        raw="used=12.5 limit=140 unit=node-h",
        note="monthly quota",
        probed_at=datetime(2026, 8, 5, 12, 20, 0),
        severity=Severity.OK,
        burn_per_day=2.5,
        runs_out=date(2026, 9, 25),
    )
    server = ServerSnapshot(
        name="meluxina",
        kind=Kind.SLURM,
        label="LuxProvide",
        ssh="meluxina",
        accounting="node-h, one whole node per hour",
        node_partitions=["gpu"],
        reachable=True,
        probed_at=datetime(2026, 8, 5, 12, 31, 0),
        probe_ms=1834,
        status="ok",
        status_note="none",
        error="budget probe timed out",
        capacity=Capacity(
            gpus_total=800,
            gpus_free=12,
            nodes_total=200,
            nodes_idle=3,
            jobs_running=1,
            jobs_pending=2,
            severity=Severity.INFO,
        ),
        budgets=[budget, Budget(kind=BudgetKind.QUOTA, account="acct2", used=3.0, limit=140.0, unit="node-h")],
        unlisted_accounts=["acct3"],
        jobs=[job],
        nodes=[node],
        gpus=[gpu],
        section_status={
            "jobs": SectionStatus(
                last_attempt_at=datetime(2026, 8, 5, 12, 31, 0),
                last_success_at=datetime(2026, 8, 5, 12, 30, 59),
                error="new queue attempt failed",
                failures=2,
                failure_kind=model.FAIL_PARSE,
                attempt_seq=7,
            )
        },
        link=SectionStatus(
            last_attempt_at=datetime(2026, 8, 5, 12, 31, 0),
            last_success_at=datetime(2026, 8, 5, 11, 0, 0),
            error="ssh: connect to host timed out",
            failures=3,
            failure_kind=model.FAIL_TRANSPORT,
            attempt_seq=5,
        ),
        alerts=[Alert(code="GRANT_EXPIRING", severity=Severity.CRIT, message="ends in 2 days")],
        severity=Severity.WARN,
    )
    return FleetSnapshot(
        generated_at=datetime(2026, 8, 5, 12, 31, 5),
        scope=["meluxina"],
        servers=[server, ServerSnapshot(name="elm", kind=Kind.BOX, local=True)],
    )


def test_round_trip_is_lossless():
    original = _fully_populated()
    restored = FleetSnapshot.from_json(original.to_json())
    assert restored == original
    assert restored.to_json() == original.to_json()
    derived = restored.servers[0].budgets[0]
    assert (derived.burn_per_day, derived.runs_out) == (None, None)  # derived: never written


def test_round_trip_survives_json_text():
    original = _fully_populated()
    restored = FleetSnapshot.from_json(json.loads(json.dumps(original.to_json())))
    assert restored == original


def test_legacy_schema_two_row_without_section_status_has_unknown_section_ages():
    doc = _fully_populated().to_json()
    for server in doc["servers"]:
        server.pop("section_status")
    restored = FleetSnapshot.from_json(doc)
    assert all(server.section_status is None for server in restored.servers)


def test_missing_key_of_a_factory_field_decodes_to_the_field_default():
    doc = ServerSnapshot(name="vale").to_json()
    for key in ("unlisted_accounts", "jobs", "alerts", "capacity", "budgets"):
        del doc[key]
    assert ServerSnapshot.from_json(doc) == ServerSnapshot(name="vale")
    fleet = FleetSnapshot.from_json({"schema_version": 3})
    assert fleet.servers == [] and fleet.scope == []


def test_types_are_rebuilt_not_left_as_strings():
    restored = FleetSnapshot.from_json(_fully_populated().to_json())
    server = restored.servers[0]
    assert isinstance(server.kind, Kind)
    assert isinstance(server.probed_at, datetime)
    assert isinstance(server.budgets[0].ends, date) and not isinstance(server.budgets[0].ends, datetime)
    assert isinstance(server.budgets[0].kind, BudgetKind)
    assert isinstance(server.budgets[1], Budget)
    assert isinstance(server.jobs[0].eta_kind, EtaKind)
    assert isinstance(server.jobs[0].start_time, datetime)
    assert isinstance(server.gpus[0].procs[0], GpuProc)
    assert isinstance(server.alerts[0].severity, Severity)


def test_schema_version_is_emitted():
    doc = _fully_populated().to_json()
    assert doc["schema_version"] == model.SCHEMA_VERSION == 3


def test_json_uses_iso_dates_and_plain_enum_values():
    doc = _fully_populated().to_json()
    server = doc["servers"][0]
    assert server["probed_at"] == "2026-08-05T12:31:00"
    assert server["budgets"][0]["ends"] == "2027-07-31"
    assert server["kind"] == "slurm"
    assert server["budgets"][0]["kind"] == "quota"
    assert server["jobs"][0]["eta_kind"] == "estimate"


def test_every_key_is_always_emitted_even_when_none():
    """Consumers rely on the shape: a default-constructed server still carries every field."""
    doc = ServerSnapshot(name="oak", kind=Kind.BOX).to_json()
    assert set(doc) == {f.name for f in fields(ServerSnapshot)}
    assert doc["probed_at"] is None
    assert doc["error"] is None


@pytest.mark.parametrize("cls", ALL_DATACLASSES, ids=lambda c: c.__name__)
def test_every_dataclass_is_json_serializable(cls):
    assert is_dataclass(cls)
    required = {"job_id": "1", "node": "n", "index": 0, "pid": 1, "name": "x", "code": "C"}
    kwargs = {f.name: required[f.name] for f in fields(cls) if f.name in required and _is_required(f)}
    instance = cls(**kwargs)
    json.dumps(instance.to_json())  # must not raise
    assert cls.from_json(instance.to_json()) == instance


def _is_required(f) -> bool:
    from dataclasses import MISSING

    return f.default is MISSING and f.default_factory is MISSING
