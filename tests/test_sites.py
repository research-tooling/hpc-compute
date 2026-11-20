"""The site recipes behind ``hpc example <site>``: each one loads clean as shipped, and none carries a value
that belongs to a user rather than to the site.

A recipe is copied verbatim into a new user's registry, so "loads without a problem" is checked on the
file exactly as it ships, placeholders included. The one value ``hpc doctor`` reports until the user fills
it in is a grant's size the site's tool does not print: inventing one would look like a real budget.
"""

import os
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

from compute import cli, config, doctor
from compute.probes import ssh

SITES = Path(config.__file__).parent / config.SITES_PACKAGE_DIR
PLACEHOLDER_ACCOUNTS = {"YOUR-PROJECT", "YOUR-PROJECT-2"}


def _recipes() -> list[Path]:
    return sorted(SITES.glob("*.yaml"))


@pytest.fixture
def recipes(monkeypatch) -> list[config.ClusterConfig]:
    monkeypatch.setattr(ssh, "_multiplex", frozenset())  # load_clusters declares the opt-ins; undo that after
    return config.load_clusters(SITES)


def test_the_sites_directory_ships_recipes():
    assert len(_recipes()) >= 1
    assert all(path.suffix == ".yaml" and not path.stem.startswith("_") for path in _recipes())


#: What the offline registry checks report on the recipes as shipped, at every level, in report order.
#: The pool's size is the user's to fill in on musica-vie, so until then the two pooled sites are reported.
SHIPPED_FINDINGS = [("musica-inn", "POOL_NO_LIMIT"), ("musica-lnz", "POOL_NO_LIMIT")]


def test_every_recipe_loads_with_no_error_and_no_key_the_tool_does_not_read(recipes):
    assert len(recipes) == len(_recipes())
    assert [(c.name, c.error) for c in recipes if c.error] == []
    assert [(c.name, p.code, p.message) for c in recipes for p in c.problems] == []
    # A key only another tool reads would be listed as ignored on a new user's first `hpc doctor`.
    assert [(c.name, c.ignored_keys) for c in recipes if c.ignored_keys] == []
    assert all(Path(c.source).stem == c.name for c in recipes)


def test_the_offline_registry_checks_report_exactly_the_expected_findings_on_the_recipes(recipes):
    """The recipes are checked together, as a user who installs all three MUSICA files has them."""
    findings: list[doctor.Finding] = []
    for cfg in recipes:
        doctor._check_cluster(cfg, date(2026, 11, 19), findings)
    doctor._check_pools(recipes, findings)
    assert [(f.cluster, f.code) for f in findings if f.code != "PLACEHOLDER"] == SHIPPED_FINDINGS
    # Until the user fills them in, every recipe is reported for the placeholders it holds.
    assert {f.cluster for f in findings if f.code == "PLACEHOLDER"} == {c.name for c in recipes}


def test_every_value_to_fill_in_is_listed_at_the_top_and_no_grant_size_is_invented(recipes):
    """Every value the user replaces is a YOUR-... placeholder named in the header. A grant's size that
    the probe does not print is the user's to give: the recipe lists it as YOUR-LIMIT and ships the key
    commented out, never with a made-up number; a grant's start date in a probe is a placeholder too."""
    for cfg in recipes:
        text = Path(cfg.source).read_text(encoding="utf-8")
        head = text[: text.index("\nname:")]
        assert "fill in every value listed here, then run `hpc doctor`:" in head, cfg.name
        placeholders = set(re.findall(r"YOUR-[A-Z0-9]+(?:-[A-Z0-9]+)*", text))
        assert all(re.search(rf"^#\s+{p}\s", head, re.MULTILINE) for p in placeholders), (cfg.name, placeholders)
        assert "NNNNNN" not in text and "ILLUSTRATIVE" not in text, cfg.name
        assert not re.search(r"start=\d", cfg.budget_probe or ""), cfg.name
        for name, alloc in cfg.allocations.items():
            assert alloc.limit is None, (cfg.name, name)
            if alloc.pool is None and "limit=" not in (cfg.budget_probe or ""):
                assert "# limit: YOUR-LIMIT" in text and "YOUR-LIMIT" in head, cfg.name


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize(("tool_prints", "expected"), [("12.5", "account=YOUR-PROJECT used=12.5 unit=gpu-h\n"), ("", "")])
def test_discoverers_probe_prints_no_row_and_fails_when_its_tool_printed_nothing(
    recipes, tmp_path, shell, tool_prints, expected
):
    """A non-zero exit fails the budget for that run, so the last good reading stays. ``accountcheck``
    lives behind a login shell's ``module``; the stubs stand in for both it and jq."""
    executable = shutil.which(shell)
    if executable is None:
        pytest.skip(f"no {shell} on this machine")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "bash").write_text("#!/bin/sh\necho '{}'\n" if tool_prints else "#!/bin/sh\nexit 1\n")
    (bin_dir / "jq").write_text(f"#!/bin/sh\ncat >/dev/null\nprintf '%s' '{tool_prints}'\n")
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    probe = next(c for c in recipes if c.name == "discoverer").budget_probe
    argv = [executable, "-f", "-c", probe] if shell == "zsh" else [executable, "-c", probe]
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path)}
    done = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=10, check=False)
    assert (done.stdout, done.returncode == 0) == (expected, bool(tool_prints))


def test_every_account_is_a_placeholder(recipes):
    accounts = {(c.name, a.account) for c in recipes for a in c.allocations.values()}
    assert accounts and all(account in PLACEHOLDER_ACCOUNTS for _, account in accounts), accounts
    assert all(config.valid_account(account) for _, account in accounts)


def test_no_recipe_names_anyones_home_directory():
    """A path under /home/ is the placeholder user (or project), never a real login."""
    pattern = re.compile(r"/home/(?!(?:YOUR-USER|YOUR-PROJECT)(?![\w-]))")
    hits = [
        f"{path.name}:{number}: {line.strip()}"
        for path in _recipes()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


def test_every_recipe_opens_with_its_own_install_instructions():
    for path in _recipes():
        head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:4])
        assert head.startswith(f"# {path.stem} — "), path.name
        assert f"~/.config/compute/clusters/{path.stem}.yaml" in head, path.name
        assert "YOUR-PROJECT" in head and "hpc doctor" in head and f"`{path.stem}`" in head, path.name


def test_example_list_names_the_templates_first_then_every_site(capsys):
    assert cli.main(["example", "--list"]) == 0
    names = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert names == ["slurm", "box", *sorted(path.stem for path in _recipes())]


def test_example_list_describes_each_site_from_its_first_line(capsys):
    assert cli.main(["example", "--list"]) == 0
    lines = {line.split()[0]: line for line in capsys.readouterr().out.splitlines()}
    assert "LuxProvide" in lines["meluxina"] and "—" not in lines["meluxina"]
    assert lines["slurm"].split(None, 1)[1] == "SLURM cluster template"


def test_example_site_prints_the_file_byte_for_byte(capsys):
    assert cli.main(["example", "meluxina"]) == 0
    assert capsys.readouterr().out.encode("utf-8") == (SITES / "meluxina.yaml").read_bytes()


def test_example_generic_templates_are_unchanged(capsys):
    assert cli.main(["example"]) == 0
    assert capsys.readouterr().out == config.EXAMPLES["slurm"]
    assert cli.main(["example", "box"]) == 0
    assert capsys.readouterr().out == config.EXAMPLES["box"]


def test_example_unknown_name_exits_1_and_names_the_known_ones(capsys):
    assert cli.main(["example", "no-such-site"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ") and "'no-such-site'" in captured.err
    for name in ("slurm", "box", *(path.stem for path in _recipes())):
        assert name in captured.err
