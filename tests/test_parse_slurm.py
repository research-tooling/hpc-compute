"""SLURM parser tests, driven by recorded squeue and sinfo output (users and accounts pseudonymized)
and by synthesized replies.

The three things worth breaking a build over: the ETA is labeled with where it came from, the
queue rank is left out when priorities do not discriminate, and a fully allocated node never
parses as idle.
"""

import time

from conftest import terminate_queue

from compute.model import EtaKind, Severity
from compute.probes import slurm

NONCE = "0123456789abcdef"


def _parse(text: str) -> slurm.QueueParse:
    """``parse_queue`` on a reply as the real command prints it (rows end in ``|<nonce>``)."""
    return slurm.parse_queue(terminate_queue(text, NONCE), NONCE)


# --------------------------------------------------------------------------- small pure helpers
def test_parse_duration_covers_every_slurm_shape():
    assert slurm.parse_duration("0:00") == 0
    assert slurm.parse_duration("8:03") == 8 * 60 + 3
    assert slurm.parse_duration("1:02:19") == 3739
    assert slurm.parse_duration("1-08:54:27") == 86400 + 8 * 3600 + 54 * 60 + 27
    assert slurm.parse_duration("2-04") == 2 * 86400 + 4 * 3600
    assert slurm.parse_duration("N/A") is None
    assert slurm.parse_duration("") is None
    assert slurm.parse_duration("garbage") is None
    # What squeue's %l prints when a time limit is not a duration.
    assert {slurm.parse_duration(t) for t in ("UNLIMITED", "Partition_Limit", "INVALID")} == {None}


def test_gres_gpus_reads_every_tres_per_node_form():
    assert slurm.gres_gpus("gres/gpu:1") == 1
    assert slurm.gres_gpus("gres/gpu:a100:4") == 4
    assert slurm.gres_gpus("gpu:2") == 2
    assert slurm.gres_gpus("gres/gpu:a100:2,gres/gpu:v100:1") == 3
    assert slurm.gres_gpus("N/A") is None
    assert slurm.gres_gpus("gres/gpu_biz:1") is None  # another GRES whose name starts with "gpu"


def test_gres_gpus_reads_type_names_with_hyphens_and_dots():
    assert slurm.gres_gpus("gres/gpu:nvidia_a100-sxm4-80gb:2") == 2
    assert slurm.gres_gpus("gres/gpu:1g.10gb:7") == 7
    assert slurm.gres_gpus("gres/gpu:nvidia_h100_80gb_hbm3:4") == 4


def test_eta_seconds_refuses_the_non_answers():
    now = "2026-08-05T12:00:00"
    assert slurm.eta_seconds(now, "2026-08-05T12:30:00") == 1800
    assert slurm.eta_seconds(now, "2026-08-05T11:30:00") == -1800  # already overdue, still a number
    assert slurm.eta_seconds(now, "Unknown") is None
    assert slurm.eta_seconds(now, "N/A") is None
    assert slurm.eta_seconds(now, "") is None
    assert slurm.eta_seconds("", "2026-08-05T12:30:00") is None


def test_queue_position_reports_depth_only_when_priorities_are_uniform():
    # A site that gives every pending job priority 1: a rank would read "1/28" for all 28 of them.
    assert slurm.queue_position({"gpu": [1] * 28}, "gpu", "1") == (None, 28)
    # Discriminating priorities: two jobs ahead of this one.
    assert slurm.queue_position({"gpu": [500, 400, 100]}, "gpu", "100") == (3, 3)
    assert slurm.queue_position({"gpu": [500, 400, 100]}, "gpu", "600") == (1, 3)
    # Nothing to compare against at all.
    assert slurm.queue_position({}, "gpu", "100") == (None, None)
    assert slurm.queue_position({"gpu": [1, 2]}, "gpu", "n/a") == (None, None)


# --------------------------------------------------------------------------- live: vale
def test_vale_queue_uses_the_partitions_next_free_slot_when_slurm_gives_no_estimate(probe_text):
    q = _parse(probe_text("queue/vale_queue.txt"))
    assert q.now == "2026-01-30T16:17:46"
    assert q.counts == {"PENDING": 1, "RUNNING": 5}
    assert sum(j.nodes for j in q.jobs if j.state == "RUNNING") == 5

    pending = next(j for j in q.jobs if j.state == "PENDING")
    assert pending.job_id == "861087_[5-9%5]"
    assert pending.reason == "(JobArrayTaskLimit)"
    assert pending.blocked is False
    # StartTime was N/A, but jobs are running in p_acct1_gres and the first ends at 16:40:29.
    assert pending.eta_kind is EtaKind.SLOT
    assert pending.eta_s == 1363
    assert pending.start_time is None
    # 17 pending jobs in that partition, priorities differ, the user's is the highest.
    assert (pending.queue_rank, pending.queue_depth) == (1, 17)

    running = next(j for j in q.jobs if j.state == "RUNNING")
    assert running.elapsed_s == slurm.parse_duration("1-08:54:27")
    assert running.nodelist == "andesite-h01"  # %R carries the nodelist while running
    assert running.severity is Severity.OK
    assert running.eta_kind is EtaKind.NONE
    assert (running.user, running.account, running.time_limit_s, running.gpus) == ("user1", "acct1", 44 * 3600, 1)


# --------------------------------------------------------------------------- live: deucalion
def test_deucalion_queue_reports_depth_not_rank_because_every_job_has_priority_one(probe_text):
    q = _parse(probe_text("queue/deucalion_queue.txt"))
    assert q.counts["RUNNING"] == 14
    assert q.counts["PENDING"] == 4

    first = next(j for j in q.jobs if j.job_id == "9713599_[0-119]")
    assert first.partition == "normal-a100-40"
    assert (first.queue_rank, first.queue_depth) == (None, 96)
    # SLURM did give this one a start estimate, two days out.
    assert first.eta_kind is EtaKind.ESTIMATE
    assert first.eta_s == 139997
    assert first.start_time is not None and first.start_time.day == 1


def test_meluxina_empty_queue_is_not_an_error(probe_text):
    q = _parse(probe_text("queue/meluxina_queue.txt"))
    assert q.jobs == [] and q.counts == {}
    assert q.now == "2026-01-30T16:17:20"


# --------------------------------------------------------------------------- live: 2026-10 recordings
def test_discoverer_queue_ranks_the_users_two_pending_jobs_among_everyones(probe_text):
    q = _parse(probe_text("queue/discoverer_queue.txt"))
    assert (q.now, q.user) == ("2026-08-29T08:23:14", "user1")
    assert q.counts == {"PENDING": 2}  # 2 of the 71 rows are the user's
    assert [j.job_id for j in q.jobs] == ["834085_[0-6]", "812893"]
    assert {(j.user, j.account, j.partition, j.gpus) for j in q.jobs} == {("user1", "acct1", "common", 1)}
    assert [j.time_limit_s for j in q.jobs] == [7200, 1800]
    # No start estimate for the user's jobs; the first of the 3 running jobs in `common` ends at 09:01:42.
    assert {(j.eta_kind, j.eta_s) for j in q.jobs} == {(EtaKind.SLOT, 2308)}
    # 68 pending jobs in the partition, two distinct priorities, the user's in the higher group.
    assert {(j.queue_rank, j.queue_depth) for j in q.jobs} == {(1, 68)}


def test_deucalion_2026_10_queue_of_other_users_only_lists_no_job_as_the_users(probe_text):
    text = probe_text("queue/deucalion_queue_recorded.txt")
    assert sum(line.count("|") >= 13 for line in text.splitlines()) == 357
    q = _parse(text)
    assert q.user == "user1" and q.jobs == [] and q.counts == {}


def test_meluxina_2026_10_queue_fills_account_time_limit_and_gpus(probe_text):
    """Meluxina shows a user only their own jobs, so the unfiltered call returns just these two."""
    q = _parse(probe_text("queue/meluxina_queue_recorded.txt"))
    assert q.counts == {"RUNNING": 2}
    assert [j.job_id for j in q.jobs] == ["9241742_1", "9241742_0"]
    assert {(j.user, j.account, j.time_limit_s, j.gpus, j.nodes) for j in q.jobs} == {("user1", "p2", 36000, 4, 1)}
    assert [j.nodelist for j in q.jobs] == ["mel3388", "mel3358"]


def test_vale_2026_10_queue_separates_the_users_jobs_from_the_partition_peers(probe_text):
    """Eleven jobs of three users in three partitions; seven are the user's, one of them a throttled array."""
    q = _parse(probe_text("queue/vale_queue_recorded.txt"))
    assert q.user == "user1" and q.counts == {"RUNNING": 6, "PENDING": 1}
    assert {j.account for j in q.jobs} == {"acct1", "acct2"} and all(j.user == "user1" for j in q.jobs)
    pending = next(j for j in q.jobs if j.state == "PENDING")
    assert pending.job_id == "163751_[17-19%5]" and slurm.reason_class(pending.reason) == "self"
    assert pending.eta_kind is EtaKind.SLOT and pending.time_limit_s == 8 * 86400 + 8 * 3600
    short = next(j for j in q.jobs if j.job_id == "950664")
    assert (short.account, short.time_limit_s, short.gpus) == ("acct2", 5 * 3600, 1)


# --------------------------------------------------------------------------- synthesized
def test_unknown_start_time_splits_into_slot_and_no_answer(probe_text):
    q = _parse(probe_text("queue/synth_unknown_start.txt"))
    by_id = {j.job_id: j for j in q.jobs}

    blocked = by_id["900001"]
    assert blocked.blocked is True and blocked.severity is Severity.CRIT
    assert blocked.eta_kind is EtaKind.SLOT and blocked.eta_s == 9000

    assert by_id["900002"].eta_kind is EtaKind.SLOT
    assert by_id["900002"].blocked is False
    # Nothing runs in `dev`, so there is no slot to point at and no estimate: say nothing.
    assert by_id["900003"].eta_kind is EtaKind.NONE and by_id["900003"].eta_s is None

    assert (by_id["900001"].queue_rank, by_id["900001"].queue_depth) == (None, 3)
    assert (by_id["900003"].queue_rank, by_id["900003"].queue_depth) == (3, 3)
    # No job has a scheduler estimate; the soonest of the slot numbers is the 9000 s one.
    assert {j.eta_kind for j in q.jobs} == {EtaKind.SLOT, EtaKind.NONE}
    assert min(j.eta_s for j in q.jobs if j.eta_kind is EtaKind.SLOT) == 9000


def _queue(*rows: str, me: str = "user1") -> str:
    return f"2026-08-05T12:00:00\n@@ME\n{me}\n@@ALL\n" + "".join(f"{row}\n" for row in rows)


def test_lines_before_the_servers_clock_are_not_taken_for_it():
    row = "1|PENDING|0:00|1|(Priority)|2026-08-05T12:30:00|300|gpu|acct1|user1|1:00:00|N/A|N/A|mine"
    banner = "Welcome to the login node. Quota: 51% used\n\n"
    q = _parse(banner + _queue(row))
    assert q.now == "2026-08-05T12:00:00" and q.jobs[0].eta_s == 1800
    assert _parse(banner + "@@ME\nuser1\n@@ALL\n").now == ""


def test_a_pipe_in_a_job_name_does_not_shift_the_other_fields():
    q = _parse(_queue("5|RUNNING|5:00|1|node01|N/A|10|gpu|acct1|user1|1:00:00|N/A|N/A|a|b|RUNNING|c"))
    job = q.jobs[0]
    assert job.name == "a|b|RUNNING|c"
    assert (job.job_id, job.state, job.partition, job.account, job.user) == ("5", "RUNNING", "gpu", "acct1", "user1")


ROW = "{}|RUNNING|5:00|1|n1|2026-08-05T11:55:00|10|gpu|{}|{}|1:00:00|N/A|2026-08-05T12:55:00|{}"


def test_a_job_name_with_a_newline_and_a_full_row_adds_no_row():
    """squeue prints %j raw. mallory's job name holds a newline and a complete pipe-separated row that
    claims to be alice's job; the line ends in the real terminator, but the record it belongs to started
    on the line before, so it is read as the rest of mallory's job name."""
    fake = "9|RUNNING|1:00|1|n1|2026-08-05T11:00:00|1|gpu|evilacct|alice|1:00:00|N/A|2026-08-05T13:00:00|fake"
    real = ROW.format(66, "acctm", "mallory", f"x\n{fake}")
    mine = ROW.format(7, "acct1", "alice", "mine")
    text = f"2026-08-05T12:00:00\n@@ME\nalice\n@@ALL\n{real}|{NONCE}\n{mine}|{NONCE}\n"
    q = slurm.parse_queue(text, NONCE)
    assert [j.job_id for j in q.jobs] == ["7"]  # no row for the id 9 of the forged line
    assert q.counts == {"RUNNING": 1}
    # The forged row is still the job's name, one space where the newline was; the job is not lost.
    as_mallory = slurm.parse_queue(text.replace("@@ME\nalice", "@@ME\nmallory"), NONCE)
    assert [(j.job_id, j.name) for j in as_mallory.jobs] == [("66", f"x {fake}")]


def test_a_marker_line_inside_a_job_name_does_not_switch_the_section():
    name = "x\n@@ME\nbob\n@@ALL"
    text = f"2026-08-05T12:00:00\n@@ME\nalice\n@@ALL\n{ROW.format(66, 'a', 'mallory', name)}|{NONCE}\n"
    text += f"{ROW.format(7, 'acct1', 'alice', 'mine')}|{NONCE}\n"
    q = slurm.parse_queue(text, NONCE)
    assert (q.user, [j.job_id for j in q.jobs]) == ("alice", ["7"])


def test_a_line_before_the_first_record_and_an_unterminated_tail_are_dropped():
    text = f"2026-08-05T12:00:00\n@@ME\nalice\n@@ALL\nsome banner\n{ROW.format(7, 'a', 'alice', 'mine')}|{NONCE}\n"
    text += ROW.format(8, "a", "alice", "cut off")  # the reply ended before this row's terminator
    assert [j.job_id for j in slurm.parse_queue(text, NONCE).jobs] == ["7"]


def test_a_pipe_in_a_name_still_works_with_the_terminator_and_a_wrong_nonce_ends_no_record():
    row = ROW.format(5, "a", "alice", "p|q")
    assert slurm.parse_queue(f"t\n@@ME\nalice\n@@ALL\n{row}|{NONCE}\n", NONCE).jobs[0].name == "p|q"
    assert slurm.parse_queue(f"t\n@@ME\nalice\n@@ALL\n{row}|fedcba9876543210\n", NONCE).jobs == []


def test_time_limit_and_gpus_are_filled_from_every_form_squeue_prints():
    limits = ("2-12:00:00", "4:00:00", "30:00", "UNLIMITED", "Partition_Limit", "INVALID")
    gres = ("gres/gpu:1", "gres/gpu:a100:4", "gpu:2", "N/A", "N/A", "N/A")
    row = "{}|PENDING|0:00|2|(Priority)|N/A|1|gpu|acct1|user1|{}|{}|N/A|job"
    rows = [row.format(i, limit, g) for i, (limit, g) in enumerate(zip(limits, gres))]
    q = _parse(_queue(*rows))
    assert [j.time_limit_s for j in q.jobs] == [216000, 14400, 1800, None, None, None]
    # %b is per node and each of these jobs asks for 2 nodes.
    assert [j.gpus for j in q.jobs] == [2, 8, 4, None, None, None]


def test_the_users_jobs_are_the_rows_of_the_replying_user_and_everyone_counts_for_the_queue():
    rows = (
        "1|PENDING|0:00|1|(Priority)|N/A|300|gpu|acct1|user1|1:00:00|N/A|N/A|mine",
        "2|PENDING|0:00|1|(Priority)|N/A|500|gpu|acct2|user2|1:00:00|N/A|N/A|theirs",
        "3|PENDING|0:00|1|(Priority)|N/A|100|gpu|acct2|user11|1:00:00|N/A|N/A|theirs",
        "4|RUNNING|30:00|1|node01|2026-08-05T11:30:00|10|gpu|acct2|user2|1:00:00|N/A|2026-08-05T12:30:00|theirs",
        "5|COMPLETING|59:00|1|node02|2026-08-05T11:00:00|10|gpu|acct2|user2|1:00:00|N/A|2026-08-05T12:00:00|theirs",
    )
    q = _parse(_queue(*rows))
    assert q.user == "user1" and [j.job_id for j in q.jobs] == ["1"]
    job = q.jobs[0]
    assert (job.queue_rank, job.queue_depth) == (2, 3)  # ranked among all three pending jobs
    # The slot bound comes from the RUNNING job only, as `squeue -t R` gave it; COMPLETING is not one.
    assert (job.eta_kind, job.eta_s) == (EtaKind.SLOT, 1800)
    # The same reply read as user2 lists user2's jobs, and "user1" is not a prefix match for "user11".
    assert [j.job_id for j in _parse(_queue(*rows, me="user2")).jobs] == ["2", "4", "5"]
    assert _parse(_queue(*rows, me="")).jobs == []


def test_a_job_of_the_user_in_a_state_other_than_pending_or_running_is_still_listed():
    states = ("COMPLETING", "CONFIGURING", "SUSPENDED")
    rows = [f"{i}|{state}|5:00|1|node01|N/A|10|gpu|acct1|user1|1:00:00|N/A|N/A|job" for i, state in enumerate(states)]
    q = _parse(_queue(*rows))
    assert [j.state for j in q.jobs] == list(states)
    assert q.counts == {"COMPLETING": 1, "CONFIGURING": 1, "SUSPENDED": 1}
    assert {j.severity for j in q.jobs} == {Severity.UNKNOWN}


def test_heterogeneous_job_components_are_kept():
    text = (
        "2026-08-05T12:00:00\n@@ME\nuser1\n@@ALL\n"
        "777+0|RUNNING|5:00|1|node01|2026-08-05T11:55:00|10|gpu|acct1|user1|1:00:00|N/A|2026-08-05T12:55:00|het\n"
        "777+1|RUNNING|5:00|2|node[02-03]|2026-08-05T11:55:00|10|cpu|acct1|user1|1:00:00|N/A|2026-08-05T12:55:00|het\n"
        "778_3|RUNNING|5:00|1|node04|2026-08-05T11:55:00|10|gpu|acct1|user1|1:00:00|N/A|2026-08-05T12:55:00|arr\n"
        "JOBID|RUNNING|5:00|1|node05|N/A|10|gpu|acct1|user1|1:00:00|N/A|N/A|not\n"
    )
    q = _parse(text)
    assert [j.job_id for j in q.jobs] == ["777+0", "777+1", "778_3"]
    assert q.counts == {"RUNNING": 3}


def test_pending_reasons_are_sorted_by_what_ends_the_wait():
    blocking = (
        "AssocMaxJobsLimit AccountNotAllowed AssocGrpCPUMinutesLimit AssocGrpBillingMinutes AssocGrpGRESMinutes "
        "QOSGrpNodeMinutes AssocMaxWallDurationPerJobLimit QOSMaxGRESPerJob QOSMaxCpuPerNode QOSMinGRES InvalidAccount "
        "InvalidQOS PartitionDown PartitionInactive PartitionTimeLimit PartitionNodeLimit JobHeldAdmin JobHeldUser "
        "DependencyNeverSatisfied BadConstraints"
    )
    waiting = (
        "AssocGrpGRES AssocGrpCpuLimit AssocGrpJobsLimit AssocGrpBillingRunMinutes AssocGrpCPURunMinutesLimit "
        "QOSGrpGRES QOSGrpGRESRunMinutes QOSMaxJobsPerUserLimit QOSMaxGRESPerUser QOSMaxSubmitJobPerUserLimit"
    )
    assert {slurm.reason_class(f"({r})") for r in blocking.split()} == {"blocking"}
    assert {slurm.reason_class(f"({r})") for r in waiting.split()} == {"waiting"}
    assert slurm.reason_class("(JobArrayTaskLimit)") == "self"
    assert {slurm.reason_class(r) for r in ("(Priority)", "(Resources)", "(ReqNodeNotAvail, UnavailableNodes:n1)", "")} == {
        None
    }

    rows = "".join(
        f"90000{i}|PENDING|0:00|1|({reason})|N/A|1|gpu|acct1|user1|1:00:00|N/A|N/A|job\n"
        for i, reason in enumerate(("AssocGrpBillingMinutes", "JobHeldAdmin", "QOSMaxJobsPerUserLimit", "JobArrayTaskLimit"))
    )
    q = _parse(f"2026-08-05T12:00:00\n@@ME\nuser1\n@@ALL\n{rows}")
    assert [j.blocked for j in q.jobs] == [True, True, False, False]
    assert [j.severity for j in q.jobs] == [Severity.CRIT, Severity.CRIT, Severity.INFO, Severity.INFO]


# --------------------------------------------------------------------------- nodes
def test_a_node_with_two_gpu_types_sums_each_field_on_its_own():
    """Gres and GresUsed are each summed over both types, so the usage is 1 of 6, not read pairwise."""
    n = slurm.parse_nodes(
        "n1|mixed|8/56/0/64|gpu:a100:2(S:0),gpu:v100:4(S:1)|gpu:a100:1(IDX:0),gpu:v100:0(IDX:N/A)|\n@@JOBS\n"
    )
    row = n.rows[0]
    assert (row.gpus_total, row.gpus_used, row.gpu_type) == (6, 1, "a100+v100")
    assert (n.gpus_total, n.gpus_free) == (6, 5)


def test_gpu_type_names_with_hyphens_and_dots_are_counted_on_a_node():
    n = slurm.parse_nodes(
        "n1|mixed|8/56/0/64|gpu:nvidia_a100-sxm4-80gb:4(S:0-1)|gpu:nvidia_a100-sxm4-80gb:1(IDX:2)|\n"
        "n2|mixed|8/56/0/64|gpu:1g.10gb:7(S:0)|gpu:1g.10gb:3(IDX:0-2)|\n@@JOBS\n"
    )
    assert [(r.gpus_total, r.gpus_used, r.gpu_type) for r in n.rows] == [
        (4, 1, "nvidia_a100-sxm4-80gb"),
        (7, 3, "1g.10gb"),
    ]


def test_gpus_on_a_node_that_takes_no_jobs_are_not_free():
    states = [
        "idle",
        "mixed-",
        "down*",
        "drained",
        "draining",
        "maint",
        "reserved",
        "idle~",
        "idle#",
        "idle$",
        "mixed@",
        "idle*",
    ]
    lines = [f"n{i}|{state}|0/64/0/64|gpu:a100:4(S:0-1)|gpu:a100:0(IDX:N/A)|" for i, state in enumerate(states)]
    n = slurm.parse_nodes("\n".join(lines) + "\n@@JOBS\n")
    assert n.gpus_total == 4 * len(states)
    assert (n.gpus_free, n.nodes_idle) == (8, 2)  # only `idle` and `mixed-` (planned by backfill) can take a job
    assert [r.severity for r in n.rows] == [Severity.OK, Severity.OK] + [Severity.WARN] * 10


def test_a_node_without_gpus_is_idle_when_none_of_its_cpus_is_allocated():
    n = slurm.parse_nodes(
        "c1|idle|0/64/0/64|(null)|(null)|\n"
        "c2|mixed|8/56/0/64|(null)|(null)|\n"
        "c3|drained|0/0/64/64|(null)|(null)|\n"
        "c4|idle|N/A|(null)|(null)|\n"
        "g1|mixed|8/56/0/64|gpu:a100:4(S:0-1)|gpu:a100:0(IDX:N/A)|\n@@JOBS\n"
    )
    assert [(r.node, r.cpus_used, r.cpus_total) for r in n.rows][:3] == [("c1", 0, 64), ("c2", 8, 64), ("c3", 0, 64)]
    # c1 and g1 (GPUs unused, CPUs busy) are idle; c3 takes no jobs and c4's CPU count is unknown.
    assert (n.nodes_idle, n.gpus_free, n.gpus_total) == (2, 4, 4)


def test_vale_sinfo_gres_capacity_and_occupancy(probe_text):
    n = slurm.parse_nodes(probe_text("nodes/vale_sinfo.txt"))
    assert [r.node for r in n.rows] == ["andesite-h01", "dgx1", "granulite", "schist", "slate"]
    assert n.gpus_total == 28
    assert n.gpus_free == 9
    assert n.nodes_idle == 1

    schist = next(r for r in n.rows if r.node == "schist")
    assert (schist.gpus_used, schist.gpus_total, schist.gpu_type) == (0, 8, "h200")
    assert schist.state == "idle" and schist.severity is Severity.OK

    full = next(r for r in n.rows if r.node == "andesite-h01")
    assert (full.gpus_used, full.gpus_total) == (8, 8)
    assert full.severity is Severity.WARN  # allocated: nothing to grab here
    assert full.users == ["user1", "user4", "user7"]
    assert (full.cpus_used, full.cpus_total) == (64, 224)

    # A GresUsed field with no (S:...) suffix still parses.
    granulite = next(r for r in n.rows if r.node == "granulite")
    assert (granulite.gpus_used, granulite.gpus_total) == (2, 3)
    assert granulite.severity is Severity.INFO


def test_fqdn_nodes_are_shortened_so_the_squeue_join_still_matches(probe_text):
    n = slurm.parse_nodes(probe_text("nodes/synth_fqdn.txt"))
    assert [r.node for r in n.rows] == ["node01", "node02", "node03"]
    assert next(r for r in n.rows if r.node == "node01").users == ["user1", "user2"]
    # (null) GRES: a node with no GPUs at all, not a node with unknown GPUs.
    none = next(r for r in n.rows if r.node == "node03")
    assert (none.gpus_total, none.gpus_used, none.gpu_type) == (0, 0, "")
    assert none.severity is Severity.INFO
    assert n.gpus_total == 8 and n.gpus_free == 4 and n.nodes_idle == 1


def test_a_compressed_node_list_expands_to_one_name_per_node():
    assert slurm.expand_hostlist("n01") == ["n01"]
    assert slurm.expand_hostlist("n[01-03,07],gpu1") == ["n01", "n02", "n03", "n07", "gpu1"]
    assert slurm.expand_hostlist("n[8-11]") == ["n8", "n9", "n10", "n11"]  # padded as written: not at all
    assert slurm.expand_hostlist("r[1-2]n[01-02].eu") == ["r1n01.eu", "r1n02.eu", "r2n01.eu", "r2n02.eu"]
    assert slurm.expand_hostlist("") == []
    # What is not a list of numbers and ranges stays as written, and nothing is ever multiplied out.
    assert slurm.expand_hostlist("n[a-b],n[3-1],n]x,n[1") == ["n[a-b]", "n[3-1]", "n]x", "n[1"]
    assert slurm.expand_hostlist("n[0-99999999]") == ["n[0-99999999]"]
    assert slurm.expand_hostlist("a[0-999]b[0-999]") == ["a[0-999]b[0-999]"]


def test_a_node_list_of_many_ranges_is_refused_early_and_cheaply():
    """Each part is under the limit but the parts together are not: a 2.4 KB list once took 9 s and 2 GB."""
    text = "n[" + ",".join(["1-99999"] * 300) + "]"
    started = time.monotonic()
    assert slurm.expand_hostlist(text) == [text]
    assert time.monotonic() - started < 1.0
    assert slurm.expand_hostlist("n[" + "9" * 5000 + "]") == ["n[" + "9" * 5000 + "]"]


def test_a_job_on_several_nodes_puts_its_user_on_each_of_them():
    """squeue prints one line per job, its nodes compressed into one field; the field is expanded,
    not read as one node name."""
    out = (
        "n01|allocated|8/0/0/8|gpu:a:4|gpu:a:4|\n"
        "n02|allocated|8/0/0/8|gpu:a:4|gpu:a:4|\n"
        "n03|mixed|4/4/0/8|gpu:a:4|gpu:a:2|\n"
        "@@JOBS\nn[01-02]|alice\nn03|bob\nn01.site.eu,n03.site.eu|carol\n"
    )
    assert {r.node: r.users for r in slurm.parse_nodes(out).rows} == {
        "n01": ["alice", "carol"],
        "n02": ["alice"],
        "n03": ["bob", "carol"],
    }


def test_untyped_gres_counts_and_a_foreign_gres_pool_does_not(probe_text):
    """Sites that never typed their GPUs report a bare `gpu:8`; Discoverer is one.

    The second node also carries `gpu_biz:1`, a separate pool that `--gres=gpu:N` never draws
    from — counting it would claim a GPU that no job can ever be scheduled onto.
    """
    n = slurm.parse_nodes(probe_text("nodes/synth_untyped_gres.txt"))
    first = next(r for r in n.rows if r.node == "gnode1")
    assert (first.gpus_total, first.gpus_used, first.gpu_type) == (8, 2, "")

    second = next(r for r in n.rows if r.node == "gnode2")
    assert (second.gpus_total, second.gpus_used) == (7, 7)
    assert n.gpus_total == 15 and n.gpus_free == 6


def test_node_command_scopes_server_side_and_never_pads_widths():
    cmd = slurm.node_command("p_gres,p_group")
    assert "-p p_gres,p_group " in cmd
    assert "NodeHost:|,StateLong:|,CPUsState:|,Gres:|,GresUsed:|" in cmd  # ':|' suffix, no widths
    assert "sort -u" in cmd and "@@JOBS" in cmd
    assert " -p " not in slurm.node_command("")
