"""GPU workstation parser tests. The recorded pair covers a busy workstation (elm) and an idle one (oak)."""

from compute.model import Severity
from compute.probes import gpu


def test_is_idle_uses_the_larger_of_2000_mib_and_five_percent():
    # Small cards: the 2000 MiB floor wins, so a leaked context does not read as "in use".
    assert gpu.is_idle(1999, 40960) is True
    assert gpu.is_idle(2048, 40960) is False
    # Big cards: 5% wins (80 GB card -> 4096 MiB).
    assert gpu.is_idle(3000, 81920) is True
    assert gpu.is_idle(4096, 81920) is False
    # With a total of 0 the floor still applies, so the answer is "idle". nvidia-smi never reports
    # a 0 MiB card, and special-casing it would add a branch for a case that cannot occur.
    assert gpu.is_idle(0, 0) is True


def test_parse_etime():
    assert gpu.parse_etime("07:12") == 432
    assert gpu.parse_etime("1:02:03") == 3723
    assert gpu.parse_etime("1-02:03:04") == 93784
    assert gpu.parse_etime("") is None
    assert gpu.parse_etime("?") is None


def test_elm_cards_split_at_the_idle_threshold(probe_text):
    c = gpu.parse_cards(probe_text("gpu/elm_cards.txt"))
    assert c.ok is True and len(c.cards) == 2
    busy, free = c.cards
    assert (busy.index, busy.mem_used_mib, busy.mem_total_mib, busy.util_pct) == (0, 2956, 40960, 85)
    assert busy.severity is Severity.INFO
    # 844 MiB on a 40 GB card is below max(2000, 2048) -> free.
    assert (free.index, free.mem_used_mib) == (1, 844)
    assert free.severity is Severity.OK


def test_oak_cards_are_all_idle(probe_text):
    c = gpu.parse_cards(probe_text("gpu/oak_cards.txt"))
    assert c.ok is True
    assert [card.severity for card in c.cards] == [Severity.OK, Severity.OK]


def test_no_nvidia_smi_is_not_an_empty_workstation():
    c = gpu.parse_cards("@@GPUS\n")
    assert c.ok is False and c.cards == []


def test_a_card_that_reports_no_number_is_unknown_and_the_others_are_still_read():
    """nvidia-smi prints ``[N/A]`` for what a card does not report: that number is unknown, and the
    rest of the card table is still read."""
    c = gpu.parse_cards("@@GPUS\n0, [N/A], 81920, 5\n1, 300, 81920, [N/A]\n2, 70000, 81920, 99\n")
    assert c.ok is True
    assert [(card.mem_used_mib, card.mem_total_mib, card.util_pct) for card in c.cards] == [
        (None, 81920, 5),
        (300, 81920, None),
        (70000, 81920, 99),
    ]
    assert [card.severity for card in c.cards] == [Severity.UNKNOWN, Severity.OK, Severity.INFO]


def test_a_command_line_with_a_pipe_in_it_is_kept_whole():
    p = gpu.parse_procs("@@GPUS\nGPU-a, 0, 81920\n@@ME\nuser1\n@@PROCS\nuser1|12|100|GPU-a|01:00|python a.py | tee log\n")
    assert p.procs[0].command == "python a.py | tee log"


def test_elm_procs_place_every_users_processes_on_their_card(probe_text):
    p = gpu.parse_procs(probe_text("gpu/elm_procs.txt"))
    assert p.me == "user2"
    assert sorted(p.cards.values()) == [(0, 40960), (1, 40960)]
    assert len(p.procs) == 6
    assert all(not proc.mine for proc in p.procs)
    # Other users' rows carry no command line or age: the probe does not spend ps calls on them.
    assert all(proc.command == "" and proc.elapsed_s is None for proc in p.procs)
    assert [proc.gpu_index for proc in p.procs] == [0, 0, 0, 0, 0, 1]

    assert {proc.user for proc in p.procs} == {"user3"}
    assert sum(proc.mem_mib for proc in p.procs) == 3732


def test_one_pid_on_two_cards_is_two_rows_but_one_card_inventory(probe_text):
    """pid 9591223 holds memory on both cards: a row on each, and still two cards in the inventory."""
    p = gpu.parse_procs(probe_text("gpu/elm_procs.txt"))
    pids = [proc.pid for proc in p.procs]
    assert pids.count(9591223) == 2
    assert len(p.cards) == 2


def test_the_users_own_processes_carry_age_and_command(probe_text):
    p = gpu.parse_procs(probe_text("gpu/synth_mine_procs.txt"))
    assert p.me == "user1"
    mine = [proc for proc in p.procs if proc.mine]
    assert len(mine) == 2
    assert mine[0].command == "python train.py --seed 1"
    assert mine[0].elapsed_s == 93784
    assert mine[0].gpu_index == 0
    # A process on a uuid the inventory never listed still counts, it just has no card.
    assert mine[1].gpu_index is None
    assert [proc.user for proc in p.procs if not proc.mine] == ["user2"]


def test_attach_procs_hangs_processes_off_their_card(probe_text):
    cards = gpu.parse_cards(probe_text("gpu/elm_cards.txt")).cards
    procs = gpu.parse_procs(probe_text("gpu/elm_procs.txt")).procs
    gpu.attach_procs(cards, procs)
    assert [len(c.procs) for c in cards] == [5, 1]
    assert cards[0].procs[0].user == "user3"


def test_the_probe_strings_ask_for_the_fields_the_parsers_read():
    """The shell command is the interface to the parsers: these are the parts they depend on."""
    assert "--query-compute-apps=pid,used_memory,gpu_uuid" in gpu.MYPROCS
    assert '[ "$u" = "$(whoami)" ]' in gpu.MYPROCS  # every user's row, only the user's own costs extra ps calls
    assert "cut -c1-70" in gpu.MYPROCS  # basenames collapsed before truncating
    assert "--format=csv,noheader,nounits" in gpu.GPU_PROBE
