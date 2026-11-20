"""``hpc add`` — detection, the generated YAML, and the directory the file is written to.

The generated file is compared against a golden string rather than key by key: a person reads the
file, so its comments (what a TODO stub means, why `ends` may be omitted) are part of the output,
and a key-by-key check would not notice when they change.

Every ssh call here is a fake serving canned text; the suite never leaves the machine.
"""

from datetime import date
from pathlib import Path

import pytest
import yaml

from conftest import nonce_of

from compute import add, config, skillimport
from compute.probes import batch, ssh

ALIAS = "newcluster"

#: What a SLURM login node answers, in the order ``add.PROBES`` asks. Two accounts on purpose: that
#: is the case where the tool must not guess which one to bill.
SLURM_REPLY = {
    "scheduler": "slurm",
    "home": "/nfs/home/user1",
    "gpus": "",
    "partitions": "p_general*\np_gpu\np_group",
    "accounts": "acct1\nacct2",
    "accounts_alt": "",
}

BOX_REPLY = {
    "scheduler": "box",
    "home": "/home/user1",
    "gpus": "NVIDIA A100-SXM4-40GB\nNVIDIA A100-SXM4-40GB\nNVIDIA RTX A6000",
    "partitions": "",
    "accounts": "",
    "accounts_alt": "",
}


def fake_ssh(reply: dict[str, str], *, fail: str | None = None):
    """A remote shell that answers ``add``'s batched detection command from ``reply``."""

    def run(alias, command, *, timeout=25.0, cancel_event=None):
        if fail is not None:
            return ssh.ProbeResult(rc=255, stderr=fail)
        assert "@@COMPUTE:SCHEDULER:" in command, "add must ask in one batched round-trip"
        nonce = nonce_of(command)
        out = []
        for name, _cmd in add.PROBES:
            out.append(batch.marker(name, nonce))
            if reply.get(name):
                out.append(reply[name])
        return ssh.ProbeResult(rc=0, stdout="\n".join(out) + "\n")

    return run


@pytest.fixture
def slurm_host(monkeypatch):
    monkeypatch.setattr(ssh, "run", fake_ssh(SLURM_REPLY))


@pytest.fixture
def box_host(monkeypatch):
    monkeypatch.setattr(ssh, "run", fake_ssh(BOX_REPLY))


# --------------------------------------------------------------------------- detection
def test_a_slurm_login_node_is_detected(slurm_host):
    det, _ = add.detect(ALIAS)
    assert det is not None
    assert det.scheduler == "slurm" and not det.is_box
    assert det.home == "/nfs/home/user1"
    assert det.partitions == ["p_general", "p_gpu", "p_group"]
    assert det.default_partition == "p_general"  # sinfo's `*` marks it; the star never reaches the file
    assert det.accounts == ["acct1", "acct2"]


def test_a_gpu_box_is_detected(box_host):
    det, _ = add.detect(ALIAS)
    assert det is not None and det.is_box
    assert det.gpus == ["NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-40GB", "NVIDIA RTX A6000"]
    assert add.gpu_summary(det.gpus) == "2x NVIDIA A100-SXM4-40GB, 1x NVIDIA RTX A6000"


def test_accounts_fall_back_to_sshare_when_sacctmgr_is_not_allowed(monkeypatch):
    reply = dict(SLURM_REPLY, accounts="", accounts_alt="acct9")
    monkeypatch.setattr(ssh, "run", fake_ssh(reply))
    det, _ = add.detect(ALIAS)
    assert det is not None and det.accounts == ["acct9"]


def test_an_account_with_shell_metacharacters_is_dropped(monkeypatch):
    """A detected account is written into the file and may later sit on a `budget_probe` command line;
    only the safe alphabet survives."""
    monkeypatch.setattr(ssh, "run", fake_ssh(dict(SLURM_REPLY, accounts="ok_acct\nbad;rm -rf /")))
    det, _ = add.detect(ALIAS)
    assert det is not None and det.accounts == ["ok_acct"]


def test_a_failed_ssh_detects_nothing(monkeypatch):
    monkeypatch.setattr(ssh, "run", fake_ssh(SLURM_REPLY, fail="ssh: Could not resolve hostname nope\n"))
    det, res = add.detect("nope")
    assert det is None
    assert "Could not resolve hostname" in res.error_line


# --------------------------------------------------------------------------- generated YAML
SLURM_GOLDEN = """\
# newcluster — written by `hpc add` on 2026-08-05 from a live probe of ssh alias `newcluster`.
# Detected values are filled in; everything commented out needs a human (or is simply optional).
# `hpc doctor` validates this file offline and names the exact key at fault.
name: newcluster
scheduler: slurm
ssh: newcluster

# SLURM does not expand '~' in #SBATCH --output, so this must stay an absolute path.
fs_root: /nfs/home/user1   # detected: $HOME on the login node

allocations:
  acct1:
    account: acct1
    # current: true           # TODO: mark one account (the default to submit with; budgets report all)
    # units: node-h           # TODO: what this site meters — not detectable over ssh
    # limit: 1000             # TODO: the grant's ceiling, from the grant letter
    # ends: 2027-07-31        # TODO: omit while the end date is not confirmed —
    #                         #       never guess one.
    # resets: monthly         # TODO: only when `limit` is refilled every month
  acct2:
    account: acct2
    # current: true           # TODO: mark one account (the default to submit with; budgets report all)
    # units: node-h           # TODO: what this site meters — not detectable over ssh
    # limit: 1000             # TODO: the grant's ceiling, from the grant letter
    # ends: 2027-07-31        # TODO: omit while the end date is not confirmed —
    #                         #       never guess one.
    # resets: monthly         # TODO: only when `limit` is refilled every month

# Partitions detected: p_general, p_gpu, p_group
defaults:
  partition: p_general   # fallback scope for `hpc nodes <name>`

# Per-node occupancy table (opt-in). Enable for a small cluster you co-own — 'is the hardware
# idle' is actionable; on a national system it is thousands of other people's nodes.
# node_overview: [p_general]

# No budget probe is detectable: every center invents its own quota tool. Write one shell line.
# The contract: it runs over ssh exactly as written, once per cluster, and prints one line per account:
#   account=<name> used=<n> [limit=<n>] [unit=<s>]  (metered)  |  account=<name> fairshare=<0..1>
# Lines join to `allocations:` by exact account match; a line's limit=/unit= beat the YAML values.
# A listed account with no line is an error, unless the probe prints the `account=* used=0`
# sentinel (for tools that omit rows for unused accounts). A needed account argument is written
# literally — the allocations above name it. See `hpc example slurm` for the worked example.
# budget_cmd: "COLUMNS=200 <site-quota-tool>"     # fallback when no probe is written: its last numeric line is shown
# budget_probe: >-
#   <site-quota-tool> 2>/dev/null | awk '/^<account-row>/ {printf "account=%s used=%s limit=%s\\n", $1, $2, $3}'

# accounting: "how time is billed here, e.g. 1 node-h = a whole 4x A100 node regardless of --gres"
# internet:
#   login: true               # can the login node reach the internet?
#   compute: false            # and the compute nodes at job runtime? `false` is air-gapped,
#                             # and `hpc doctor` then says so.
"""


def test_the_generated_slurm_yaml_matches_the_golden(slurm_host):
    det, _ = add.detect(ALIAS)
    assert add.generate_yaml(ALIAS, ALIAS, det, today=date(2026, 8, 5)) == SLURM_GOLDEN


def test_the_generated_yaml_loads_back_as_the_cluster_it_describes(slurm_host, tmp_path):
    det, _ = add.detect(ALIAS)
    (tmp_path / f"{ALIAS}.yaml").write_text(add.generate_yaml(ALIAS, ALIAS, det))
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.name == ALIAS and cfg.ssh == ALIAS
    assert cfg.fs_root == "/nfs/home/user1"
    assert cfg.default_partition == "p_general"
    assert sorted(cfg.allocations) == ["acct1", "acct2"]
    assert cfg.node_overview is None  # the per-node table stays opt-in, as a commented stub
    assert cfg.ignored_keys == []  # nothing written is a key this tool does not read


def test_a_cluster_whose_home_was_not_detected_gets_no_fs_root(tmp_path):
    text = add.generate_yaml("nohome", ALIAS, add.Detected(accounts=["acct1"]))
    assert "# fs_root: /absolute/path" in text
    (tmp_path / "nohome.yaml").write_text(text)
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.fs_root is None and cfg.problems == []


def test_one_account_is_marked_current_but_two_are_never_guessed(monkeypatch, tmp_path):
    monkeypatch.setattr(ssh, "run", fake_ssh(dict(SLURM_REPLY, accounts="only1")))
    det, _ = add.detect(ALIAS)
    (tmp_path / "one.yaml").write_text(add.generate_yaml("one", ALIAS, det))
    (cfg,) = config.load_clusters(tmp_path)
    assert config.select_allocation(cfg).name == "only1"

    monkeypatch.setattr(ssh, "run", fake_ssh(SLURM_REPLY))
    det, _ = add.detect(ALIAS)
    (tmp_path / "one.yaml").unlink()
    (tmp_path / "two.yaml").write_text(add.generate_yaml("two", ALIAS, det))
    (cfg,) = config.load_clusters(tmp_path)
    assert config.select_allocation(cfg).ambiguous  # the human picks; the tool refuses to


@pytest.mark.parametrize("account", ["12345", "0123", "1e5", "no", "@site", "acct:"])
def test_an_account_yaml_would_not_read_back_as_text_is_written_quoted(monkeypatch, tmp_path, account):
    """A detected account goes into the file as a mapping key and as a value. Bare, ``12345`` loads
    as a number and ``no`` as a boolean; the file must give back the account that was detected."""
    monkeypatch.setattr(ssh, "run", fake_ssh(dict(SLURM_REPLY, accounts=account)))
    det, _ = add.detect(ALIAS)
    assert det.accounts == [account]
    (tmp_path / "quoted.yaml").write_text(add.generate_yaml("quoted", ALIAS, det))
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.error is None and cfg.problems == []
    assert {name: a.account for name, a in cfg.allocations.items()} == {account: account}


def test_a_plain_scalar_stays_bare_so_generated_files_keep_their_shape():
    assert [add.yaml_scalar(text) for text in ("acct1", "proj-dev-2026x07-123g", "p_general")] == [
        "acct1",
        "proj-dev-2026x07-123g",
        "p_general",
    ]
    assert add.yaml_scalar("12345") == '"12345"'


#: Text that YAML reads as something else when written bare: another type, a cut-off string, a second
#: key, an alias, a merge key, a document that does not parse.
HOSTILE = [
    "x\nlocal: true", "x\r\nstatus: disabled", "x\u2028y", "x\x85y", "/home/a #b", "a: b", "trailing:", "yes", "0123",
    "1e3", ".inf", "null", "~", "2027-13-01", "@gpu", "*x", "&a", "!tag", "%p", "`t", "- item", "[a]", "{a: 1}", "<<",
    "'single", '"double', "back\\slash", " lead", "trail ", "tab\there", "é", "emoji \U0001F600", "\x00",
]  # fmt: skip


@pytest.mark.parametrize("value", HOSTILE)
def test_every_value_in_a_generated_file_loads_back_as_written_and_adds_no_key(value):
    det = add.Detected(home=value, partitions=[value], default_partition=value, accounts=[value], gpus=[value])
    assert yaml.safe_load(add.generate_yaml("n", "alias", det)) == {
        "name": "n",
        "scheduler": "slurm",
        "ssh": "alias",
        "fs_root": value,
        "allocations": {value: {"account": value, "current": True}},
        "defaults": {"partition": value},
    }
    box = add.Detected(scheduler="box", home=value, gpus=[value])
    box_file = {"name": "n", "scheduler": "none", "ssh": "alias", "fs_root": value}
    assert yaml.safe_load(add.generate_yaml("n", "alias", box)) == box_file

    spec = {"nodes": 2, "gpus": 4, "model": value, "owner": value, "note": value}
    node_lines, total = skillimport._node_lines({value: spec})
    mapped = skillimport.Mapped(
        name="n", ssh="alias", source=value, label=value, ssh_todo=value, fs_root=value, partition=value,
        allocations=[skillimport.MappedAllocation(name=value, account=value, fs_root=value, current=True)],
        quota_command=value, quota_parser=value, quota_unit=value, node_lines=node_lines, total_nodes=total,
    )  # fmt: skip
    assert yaml.safe_load(skillimport.generate_yaml(mapped)) == {
        "name": "n",
        "scheduler": "slurm",
        "ssh": "alias",
        "fs_root": value,
        "allocations": {value: {"account": value, "fs_root": value, "current": True}},
        "defaults": {"partition": value},
    }
    unresolved = skillimport.Mapped(name="n", ssh="alias", source=value, fs_root_from="none", fs_root_raw=value)
    assert yaml.safe_load(skillimport.generate_yaml(unresolved)) == {"name": "n", "scheduler": "slurm", "ssh": "alias"}


def test_a_detected_partition_the_loader_would_refuse_is_left_out(monkeypatch):
    monkeypatch.setattr(ssh, "run", fake_ssh(dict(SLURM_REPLY, partitions="a:b\n@gpu\n*x\ngpu*\nyes")))
    det, _ = add.detect(ALIAS)
    assert det.partitions == ["gpu", "yes"] and det.default_partition == "gpu"


def test_a_box_whose_home_was_not_detected_gets_a_commented_fs_root(tmp_path):
    text = add.generate_yaml("box1", ALIAS, add.Detected(scheduler="box"))
    assert '# fs_root: "~"' in text and "\nfs_root:" not in text
    (tmp_path / "box1.yaml").write_text(text)
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.fs_root is None and cfg.problems == []


def test_the_generated_box_yaml_has_no_grant_machinery(box_host, tmp_path):
    det, _ = add.detect(ALIAS)
    text = add.generate_yaml("box1", ALIAS, det)
    assert "scheduler: none" in text
    assert "2x NVIDIA A100-SXM4-40GB" in text
    assert "\nallocations:" not in text and "\nbudget_probe:" not in text
    (tmp_path / "box1.yaml").write_text(text)
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.kind.value == "box" and cfg.fs_root == "/home/user1"
    assert cfg.ignored_keys == []


# --------------------------------------------------------------------------- where it writes
def test_an_explicit_config_dir_is_used_verbatim(monkeypatch, tmp_path):
    monkeypatch.setattr(config.Path, "home", staticmethod(lambda: tmp_path / "empty-home"))
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path / "scratch"))
    directory = add.target_dir()
    assert directory == tmp_path / "scratch"


def test_a_missing_explicit_config_dir_beside_a_registry_in_use_is_an_error_naming_both(monkeypatch, tmp_path, capsys):
    from compute import cli

    home = tmp_path / "home"
    in_use = home / ".config" / "compute" / "clusters"
    in_use.mkdir(parents=True)
    monkeypatch.setattr(config.Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path / "missing"))
    with pytest.raises(add.TargetDirError, match="unset COMPUTE_CONFIG_DIR"):
        add.target_dir()
    assert cli.main(["add", ALIAS]) == 1  # before any ssh: the suite's network guard would fail the probe
    err = capsys.readouterr().err
    assert str(tmp_path / "missing") in err and str(in_use) in err
    assert not (tmp_path / "missing").exists() and list(in_use.iterdir()) == []

    (tmp_path / "missing").mkdir()  # created: it is the directory every command reads, and the one written to
    assert add.target_dir() == tmp_path / "missing"


@pytest.mark.parametrize("name", ["../escaped", "a/b", "x;id", ".hidden", "_skipped", "two words"])
def test_a_name_that_cannot_be_a_file_name_is_refused_before_any_probe(monkeypatch, tmp_path, capsys, name):
    from compute import cli

    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path / "clusters"))
    (tmp_path / "clusters").mkdir()
    assert cli.main(["add", name]) == 1  # before any ssh: the suite's network guard would fail the probe
    assert "cannot be a server name" in capsys.readouterr().err
    assert [p.relative_to(tmp_path) for p in tmp_path.rglob("*")] == [Path("clusters")]


def test_an_existing_file_is_never_overwritten(monkeypatch, tmp_path, capsys):
    """Onboarding must not be a way to lose a hand-tuned config (budget_probe, grant limits, notes)."""
    from compute import cli

    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    original = "name: newcluster\n# hand-written, with a budget_probe someone worked out\n"
    (tmp_path / f"{ALIAS}.yaml").write_text(original)
    monkeypatch.setattr(ssh, "run", fake_ssh(SLURM_REPLY))

    assert cli.main(["add", ALIAS]) == 1
    assert (tmp_path / f"{ALIAS}.yaml").read_text() == original
    assert "already exists" in capsys.readouterr().err


def test_a_symlink_at_the_target_is_replaced_not_followed(tmp_path):
    """``write_text`` would have written through the link and changed the file it points at."""
    outside = tmp_path / "outside.yaml"
    outside.write_text("precious\n")
    (tmp_path / "clusters").mkdir()
    link = tmp_path / "clusters" / "box.yaml"
    link.symlink_to(outside)

    add.write_file(link, "name: box\n")

    assert not link.is_symlink() and link.read_text() == "name: box\n"
    assert outside.read_text() == "precious\n"
    assert (link.stat().st_mode & 0o777) == 0o644
    assert [p.name for p in link.parent.iterdir()] == ["box.yaml"]  # no temporary file left behind


def test_a_dangling_symlink_at_the_target_is_replaced_and_its_target_never_created(tmp_path):
    link, nowhere = tmp_path / "box.yaml", tmp_path / "not-there.yaml"
    link.symlink_to(nowhere)
    add.write_file(link, "name: box\n")
    assert not link.is_symlink() and link.read_text() == "name: box\n"
    assert not nowhere.exists()


def test_without_an_override_the_compute_dir_is_the_target_before_and_after_it_exists(monkeypatch, tmp_path):
    """On a fresh machine the directory is named although it does not exist yet (it is created when the
    file is written); once it exists, it is the one in use."""
    home = tmp_path / "home"
    home.mkdir()
    clusters = home / ".config" / "compute" / "clusters"
    monkeypatch.delenv(config.CONFIG_ENV, raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))  # config.Path and add.Path are this class
    assert add.target_dir() == clusters and not clusters.exists()
    clusters.mkdir(parents=True)
    assert config.config_dir() == clusters
    assert add.target_dir() == clusters
