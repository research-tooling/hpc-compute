"""The fixture recorder (``scripts/record_fixtures.py``): what it writes, and where it refuses to."""

import importlib.util
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from conftest import terminate_queue

from compute import config
from compute.probes import budget, gpu, slurm, ssh

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "record_fixtures.py"
REPLIES = {
    # The login appears in the first file recorded, before the reply that names it as the user's own.
    gpu.GPU_PROBE: "@@GPUS\n0, 1, 40960, 0\nnote from secretlogin\n",
    gpu.MYPROCS: "@@GPUS\nGPU-a, 0, 40960\n@@ME\nsecretlogin\n@@PROCS\n",
    budget.DISK_CMD: "/dev/sda1  984G  426G  518G  46% /home/secretlogin\n",
}


def _recorder(monkeypatch, fixture_dir, name, replies):
    """The script's ``main``, run on the fixture registry's server ``name`` with the canned ``replies``
    (command -> stdout). Returns ``(run, writes)``: ``run(*args)`` gives the exit status, ``writes``
    every ``(path, text)`` written."""
    spec = importlib.util.spec_from_file_location("record_fixtures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    chosen = [c for c in config.load_clusters(fixture_dir) if c.name == name]
    monkeypatch.setattr(config, "load_clusters", lambda *args, **kwargs: chosen)

    def reply(alias, command, **kwargs):
        if command == slurm.queue_command(module.RECORD_NONCE):  # rows end in the call's nonce, the recorder strips it
            return ssh.ProbeResult(rc=0, stdout=terminate_queue(replies["queue"], module.RECORD_NONCE))
        return ssh.ProbeResult(rc=0, stdout=replies[command])

    monkeypatch.setattr(ssh, "run", reply)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)  # the wait between two budget calls
    writes: list[tuple[Path, str]] = []
    real_write = Path.write_text

    def write_text(path, data, *args, **kwargs):
        writes.append((path, data))
        return real_write(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)

    def run(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), *args])
        return module.main()

    return run, writes


@pytest.fixture
def recorder(monkeypatch, fixture_dir):
    """``_recorder`` on the fixture registry's elm."""
    return _recorder(monkeypatch, fixture_dir, "elm", REPLIES)


def test_an_account_is_redacted_in_every_file_including_one_only_the_budget_tool_names(monkeypatch, fixture_dir, tmp_path):
    meluxina = {c.name: c for c in config.load_clusters(fixture_dir)}["meluxina"]
    queue = (
        "2026-11-20T10:00:00\n@@ME\nalice\n@@ALL\n1|PENDING|0:00|1|Priority|N/A|90|gpu|strangeacct|bob|2:00:00|N/A|N/A|run\n"
    )
    replies = {
        "queue": queue,
        meluxina.budget_probe: "account=p1 used=2 limit=140\naccount=p777777 used=3 limit=99\n",
        meluxina.budget_cmd: "p1 1 2 140 1%\np777777 1 3 99 3%\nstrangeacct 1 1 9 1%\nDATA ALLOCATIONS\n",
    }
    run, writes = _recorder(monkeypatch, fixture_dir, "meluxina", replies)
    assert run("--redact", "--out", str(tmp_path / "out")) == 0
    assert len(writes) == 3
    assert [path.name for path, text in writes if any(token in text for token in ("p777777", "strangeacct"))] == []
    assert "DATA ALLOCATIONS" in dict((path.name, text) for path, text in writes)["meluxina_cmd.txt"]


def test_a_redacted_recording_never_writes_an_unredacted_byte(recorder, tmp_path):
    run, writes = recorder
    assert run("--redact", "--out", str(tmp_path / "out")) == 0
    assert sorted(path.relative_to(tmp_path / "out").as_posix() for path, _ in writes) == [
        "disk/elm_df.txt",
        "gpu/elm_cards.txt",
        "gpu/elm_procs.txt",
    ]
    assert [path for path, text in writes if "secretlogin" in text] == []


def test_an_unredacted_recording_needs_an_output_directory_outside_the_repo(recorder, tmp_path):
    run, writes = recorder
    assert run() == 1  # the default output directory is the repository's tests/fixtures
    assert run("--out", str(SCRIPT.parent.parent / "tests" / "fixtures")) == 1
    assert run("--out", str(SCRIPT.parent.parent / "elsewhere")) == 1
    assert writes == []
    assert run("--out", str(tmp_path / "raw")) == 0
    assert any("secretlogin" in text for _, text in writes)


def test_rename_replaces_names_in_the_text_and_the_file_names_after_redaction(monkeypatch, fixture_dir, tmp_path):
    replies = {
        gpu.GPU_PROBE: "@@GPUS\n0, 1, 40960, 0\nfrom elm-n1 (ELM, \x1b[1melm\x1b[0m), not elmwood\n",
        gpu.MYPROCS: "@@GPUS\nGPU-a, 0, 40960\n@@ME\nsecretlogin\n@@PROCS\n",
        budget.DISK_CMD: "/dev/sda1  984G  426G  518G  46% /home/secretlogin on elm-n1\n",
    }
    mapping = tmp_path / "rename.tsv"
    mapping.write_text("# old<TAB>new\n\nelm\tbirch\nelm-n1\tbirch-x01\n")
    run, writes = _recorder(monkeypatch, fixture_dir, "elm", replies)
    assert run("--redact", "--rename", str(mapping), "--out", str(tmp_path / "out")) == 0
    written = {path.relative_to(tmp_path / "out").as_posix(): text for path, text in writes}
    assert sorted(written) == ["disk/birch_df.txt", "gpu/birch_cards.txt", "gpu/birch_procs.txt"]
    # The longer name first, the case kept, an ANSI escape is a separator, a longer word is left alone.
    assert "from birch-x01 (BIRCH, \x1b[1mbirch\x1b[0m), not elmwood\n" in written["gpu/birch_cards.txt"]
    assert written["disk/birch_df.txt"].endswith("/home/user1 on birch-x01\n")  # redacted first, then renamed
    assert not any("elm" in text.replace("elmwood", "") for text in written.values())

    mapping.write_text("elm birch\n")  # a space, not a tab: refused before anything is written
    writes.clear()
    assert run("--redact", "--rename", str(mapping), "--out", str(tmp_path / "out2")) == 1
    assert writes == []


# --------------------------------------------------------------------------- anonymization
@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("record_fixtures_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QUEUE = (
    "2027-05-18T10:59:37\n@@ME\nuser1\n@@ALL\n"
    "351902|RUNNING|3:02:04|1|gnx[0501-0504,0510]|2027-05-18T07:57:33|12174|gpu|acct1|user2|10:00:00|N/A|2027-05-18T17:57:33|job1\n"
    "351877_[17-19%5]|PENDING|0:00|1|(ReqNodeNotAvail, Unavailable:gnx0502)|N/A|10523|gpu|acct1|user1|8-08:00:00|N/A|N/A|job2\n"
    "351877_7|RUNNING|14:56:24|1|gnx0511|2027-05-17T20:03:13|11715|gpu|acct1|user1|8-08:00:00|N/A|2027-05-26T04:03:13|job2\n"
    "9000001|PENDING|0:00|1|(Priority)|N/A|1|gpu|acct9|user9|1-00:00:00|N/A|N/A|job9\n"
)


def test_job_ids_get_random_ids_of_the_same_length_in_the_same_order(script):
    rng = random.Random(1)
    ids = script.queue_job_ids(QUEUE)
    assert ids == ["351902", "351877", "9000001"]
    mapping = script.job_id_mapping(ids, rng, keep={"9000001"})
    assert mapping["9000001"] == "9000001"
    assert len(mapping["351902"]) == len(mapping["351877"]) == 6
    assert mapping["351877"] < mapping["351902"] and not set(ids[:2]) & set(mapping.values())
    out = script.renumber_jobs(QUEUE, mapping).splitlines()
    assert out[4].startswith(mapping["351902"] + "|RUNNING|")
    assert out[5].startswith(mapping["351877"] + "_[17-19%5]|") and out[6].startswith(mapping["351877"] + "_7|")
    assert out[7].startswith("9000001|")
    # A job known from another file keeps the ID it got there.
    again = script.job_id_mapping(ids[:2], rng, keep={"9000001"}, known={"351902": "123456"})
    assert again["351902"] == "123456" and again["351877"] != "351877"


def test_times_move_by_one_offset_and_durations_stay(script):
    rng = random.Random(2)
    offset = script.random_time_offset(rng)
    assert timedelta(days=20) <= abs(offset) <= timedelta(days=200) and offset.total_seconds() % 60 == 0
    out = script.shift_times(QUEUE + "COMPUTE USAGE FROM 2027-02-01 to NOW\n", offset)
    first, _, _, _, running = out.splitlines()[:5]
    clock = datetime.fromisoformat(first)
    assert clock == datetime(2027, 5, 18, 10, 59, 37) + offset
    start, end = (datetime.fromisoformat(f) for f in (running.split("|")[5], running.split("|")[12]))
    assert end - start == timedelta(hours=10) and clock - start == timedelta(hours=3, minutes=2, seconds=4)
    assert "|3:02:04|" in running and "|N/A|" in out and "8-08:00:00" in out
    assert out.endswith(f"FROM {(datetime(2027, 2, 1) + offset):%Y-%m-%d} to NOW\n")


def test_node_numbers_move_by_one_offset_per_prefix_in_names_ranges_and_reasons(script):
    prefixes = script.queue_node_prefixes(QUEUE)
    assert prefixes == {"gnx"}  # the reason in parentheses and the job names are not node columns
    numbers = script.node_numbers(QUEUE, prefixes)
    assert sorted(numbers["gnx"]) == sorted(["0501", "0504", "0510", "0502", "0511"])
    offsets = script.node_offsets(numbers, random.Random(3))
    d = offsets["gnx"]
    assert d != 0 and 0 <= 501 + d and 511 + d <= 9999
    out = script.shift_nodes(QUEUE, offsets)
    assert f"|gnx[{501 + d:04d}-{504 + d:04d},{510 + d:04d}]|" in out  # both ends of a range, width kept
    assert f"Unavailable:gnx{502 + d:04d})" in out and f"|gnx{511 + d:04d}|" in out
    assert "|node|" not in QUEUE and script.shift_nodes("node|dgx1|job1", offsets) == "node|dgx1|job1"


def test_a_node_offset_keeps_unpadded_numbers_at_their_width(script):
    for seed in range(20):
        offsets = script.node_offsets({"mel": ["2062", "2032"]}, random.Random(seed))
        assert 1000 <= 2032 + offsets["mel"] and 2062 + offsets["mel"] <= 9999 and offsets["mel"] != 0


def test_process_ids_are_replaced_once_per_process_across_both_cards(script):
    text = (
        "@@GPUS\nGPU-a, 0, 40960\n@@ME\nuser2\n@@PROCS\n"
        "user3|6102838|826|GPU-a||\nuser3|6107421|420|GPU-a||\nuser3|6107421|822|GPU-b||\n"
    )
    out = script.renumber_pids(text, random.Random(4))
    rows = [line.split("|") for line in out.splitlines()[5:]]
    assert rows[1][1] == rows[2][1] and rows[0][1] != rows[1][1]
    assert all(len(row[1]) == 7 for row in rows) and not {"6102838", "6107421"} & {row[1] for row in rows}
    assert [row[2:] for row in rows] == [["826", "GPU-a", "", ""], ["420", "GPU-a", "", ""], ["822", "GPU-b", "", ""]]
    assert out.startswith("@@GPUS\nGPU-a, 0, 40960\n@@ME\nuser2\n@@PROCS\n")


def test_the_redaction_path_anonymizes_a_recording_as_a_whole(script):
    files = {"queue/x_queue.txt": QUEUE, "gpu/x_procs.txt": "@@PROCS\nu|4242|1|GPU-a||\n"}
    out = script.anonymize_recording(files, random.Random(5), keep_jobs={"9000001"})
    queue = out["queue/x_queue.txt"].splitlines()
    assert queue[0] != "2027-05-18T10:59:37" and "9000001|PENDING" in out["queue/x_queue.txt"]
    assert "351902" not in out["queue/x_queue.txt"] and "gnx0502" not in out["queue/x_queue.txt"]
    assert out["gpu/x_procs.txt"].splitlines()[1].split("|")[1] != "4242"
