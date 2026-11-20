"""The command line's shape: which flags each command takes, where they may stand, and the values they
accept. Parsing only — nothing here probes a server."""

import argparse

import pytest

from compute import cli


def _options(command: str) -> set[str]:
    parser = cli._subcommands(cli.build_parser())[command]
    return {flag for action in parser._actions for flag in action.option_strings if flag.startswith("--")} - {"--help"}


PROBING = {"--color", "--json", "--strict", "--timeout", "--cached", "--max-age", "--no-batch"}


def test_each_command_offers_exactly_the_flags_it_acts_on():
    assert {command: _options(command) for command in cli._subcommands(cli.build_parser())} == {
        "info": PROBING | {"--detail"},
        "jobs": PROBING | {"--all"},
        "nodes": PROBING | {"--all-partitions"},
        "gpus": PROBING,
        "budget": PROBING | {"--account"},
        "doctor": {"--color", "--json", "--probe", "--timeout", "--no-batch"},
        "html": {"--color", "--output", "--timeout", "--cached", "--max-age", "--no-batch"},
        "serve": {"--color", "--bind", "--port", "--refresh"},
        "watch": {"--color", "--interval"},
        "add": {"--color", "--ssh", "--from-skill", "--force", "--timeout"},
        "example": {"--color", "--list"},
    }


def test_every_option_and_every_server_argument_has_a_help_text():
    parser = cli.build_parser()
    missing = [
        (command, action.dest)
        for command, sub in cli._subcommands(parser).items()
        for action in sub._actions
        if not action.help
    ]
    assert missing == []
    assert cli._subcommands(parser)["add"]._option_string_actions["--ssh"].metavar == "ALIAS"
    top = parser.format_help()
    assert "hpc -d" in top and "hpc SERVER" in top


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (["--json", "budget"], ["budget", "--json"]),
        (["--cached", "jobs", "vale"], ["jobs", "vale", "--cached"]),
        (["--timeout", "5", "budget"], ["budget", "--timeout", "5"]),
        (["--timeout=5", "--json", "gpus"], ["gpus", "--timeout=5", "--json"]),
        (["--color", "never", "doctor"], ["doctor", "--color", "never"]),
        (["--json", "vale"], ["info", "vale", "--json"]),
    ],
)
def test_a_flag_before_the_command_is_the_commands_flag(before, after):
    parser = cli.build_parser()
    assert parser.parse_args(cli.with_default_command(before, parser)) == parser.parse_args(after)


def test_a_server_name_with_h_shows_the_overviews_help(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["vega", "-h"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("usage: hpc info")


@pytest.mark.parametrize(
    ("argv", "flag"),
    [
        (["--timeout", "0"], "--timeout"),
        (["--timeout", "-5"], "--timeout"),
        (["--timeout", "nan"], "--timeout"),
        (["--timeout", "inf"], "--timeout"),
        (["--max-age", "-1"], "--max-age"),
        (["--max-age", "nan"], "--max-age"),
        (["watch", "--interval", "0"], "--interval"),
        (["serve", "--refresh", "inf"], "--refresh"),
        (["serve", "--refresh", "nan"], "--refresh"),
        (["serve", "--refresh", "-5"], "--refresh"),
        (["serve", "--port", "70000"], "--port"),
        (["serve", "--port", "-1"], "--port"),
        (["serve", "--port", "abc"], "--port"),
    ],
)
def test_a_value_out_of_range_is_refused_at_parse_time_with_the_flags_name(capsys, argv, flag):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 2
    assert f"argument {flag}: must be" in capsys.readouterr().err


def test_the_values_that_mean_off_or_any_still_parse():
    parser = cli.build_parser()
    assert parser.parse_args(["serve", "--refresh", "0", "--port", "0"]).refresh == 0
    assert parser.parse_args(["info", "--max-age", "0"]).max_age == 0
    with pytest.raises(argparse.ArgumentTypeError):
        cli._seconds(zero=False)("0")


def test_a_flag_a_command_does_not_act_on_is_refused(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["add", "newbox", "--cached"])
    assert stop.value.code == 2 and "unrecognized arguments: --cached" in capsys.readouterr().err
