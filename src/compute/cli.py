"""Command line entry point.

Offline commands: ``hpc doctor`` (registry check plus the cluster/grant inventory) and
``hpc example`` (print a commented YAML template, or a site recipe). Probing commands: the default fleet view
(``hpc [SERVER] [-d]``) plus the four scoped ones — ``gpus``, ``budget``, ``jobs``, ``nodes`` —
each of which collects only the sections it needs, so a scoped command costs fewer ssh round-trips
than the full view.

Three commands write files: ``hpc html`` publishes the fleet view as a static page (plus a plain-text
copy) for a timer to refresh; ``hpc add`` writes a new server's cluster file into the configuration
directory, either ssh-detected (``add.py``) or imported from the job-submission skill's cluster file
(``skillimport.py``, offline; a drift check when the file it would write already exists); and
``hpc serve --refresh`` republishes the page as it goes.

``hpc`` with no command means the fleet view, so ``hpc cluster-a``, ``hpc -d`` and ``hpc --json`` all
work: an argument that is not a known command is read as a server name. A command's flags may come
before or after it (``hpc --json budget``).

Text output goes through ``render.terminal``; ``--json`` dumps the same snapshot as a document.
Color is decided once here (``--color`` -> ``render.ui.set_color_mode``) and nowhere else.

Every status probe goes through ``refresh``: the probe gate (``gate.py``) decides per server which
sections are old enough to ask again, the rest is rendered from the cache file ``last.json``, and the
result is folded back into that file. So a second ``hpc`` within the minute makes no connection to a
cluster at all. ``--cached`` renders the stored snapshot with zero ssh; ``--max-age SECS`` reuses
anything attempted less than SECS ago. A partial-scope run merges: ``hpc gpus`` refreshes the workstations
and leaves the clusters' rows — and their ``probed_at`` — untouched. The one ssh call outside the
gate is ``hpc add``'s detection, which asks a host that is not in the registry yet what it is.

While a live pass is in flight and stderr is a terminal, one line there names the servers that have
not answered yet (``waiting: cluster-a, cluster-b``); it is erased before the view prints. Ctrl-C stops the
running ssh calls and exits 130.

For scripts: ``--strict`` exits 3 when a requested server is unreachable or a requested section's
last attempt failed. Under ``--json`` a command that cannot produce its document prints
``{"error": {"code": ..., "message": ...}}`` on stdout and exits non-zero; ``--account`` filters the
document's budgets, while ``-d`` and ``--all`` change nothing there (the document always carries
every job and every detail row).

Exit codes: 0 fine, 1 the command could not do what was asked (nothing to show, a refused input, an
internal error), 2 doctor findings or a usage error, 3 ``--strict`` and something did not answer,
130 interrupted, 141 stdout closed by its reader.
"""

from __future__ import annotations

# Loading the modules is the first tenth of a second of every run, before `main` exists to catch a
# Ctrl-C; one that arrives here ends the run the way `main` would, with 130 and no traceback.
try:
    import argparse
    import dataclasses
    import json
    import math
    import os
    import shutil
    import sys
    import threading
    from collections.abc import Callable
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from . import __version__, add, cache, collect, config, doctor, gate, refresh, serve, skillimport
    from .model import OUT_OF_SERVICE, Budget, BudgetKind, FleetSnapshot, Kind, ServerSnapshot
    from .probes import budget as budget_probe
    from .probes import ssh
    from .render import html, jsonout, terminal, ui
    from .render.ui import c
except KeyboardInterrupt:
    raise SystemExit(130) from None

_MARK = {doctor.HARD: "✗", doctor.WARN: "!", doctor.NOTE: "·"}

#: How the inventory names a server's kind.
_KIND_WORD = {Kind.SLURM: "slurm", Kind.BOX: "workstation"}


def _shown(value: object) -> str:
    """Text from a cluster file or a server as printed, at its full length: every character a terminal
    would act on (an escape sequence, a tab, a bidirectional control) is written as its escape, and a
    line break becomes a space."""
    text = value if isinstance(value, str) else str(value)
    return config.shown_lines(text).replace("\n", " ")


def _one_line(text: str, width: int = 80) -> str:
    """``text`` as one printed line of at most ``width`` characters: its first line, cut with ``…``
    where anything was left out."""
    lines = text.splitlines() or [""]
    line = lines[0]
    if len(line) > width or len(lines) > 1:
        line = line[: width - 1] + "…"
    return _shown(line)


# --------------------------------------------------------------------------- doctor
def _print_inventory(report: doctor.DoctorReport) -> None:
    n_alloc = sum(len(cl.allocations) for cl in report.clusters)
    where = _shown(report.config_dir) if report.config_dir else "(no config directory found)"
    print(f"config: {where}")
    print(f"        {len(report.clusters)} server(s), {n_alloc} grant(s)")

    for cfg in report.clusters:
        print()
        head = [_shown(cfg.name), _KIND_WORD.get(cfg.kind, str(cfg.kind))]
        if cfg.local:
            head.append("local")
        elif config.is_local(cfg):
            head.append(f"local (this machine; ssh:{_shown(cfg.ssh)} unused here)")
        elif cfg.ssh:
            head.append(f"ssh:{_shown(cfg.ssh)}")
        head.append(f"fs_root:{_shown(cfg.fs_root or '-')}")
        if cfg.status:
            head.append(f"status:{_shown(cfg.status)}")
        print("  ".join(head))
        if cfg.error:
            print(f"    {_MARK[doctor.HARD]} does not load — {_shown(cfg.error)}")
            continue
        if cfg.accounting:
            print(f"    accounting: {_shown(cfg.accounting)}")
        # Only the absences are worth a line. "Both reachable" is the unremarkable case and printing
        # it for every cluster would bury the one site where a job cannot reach the network.
        if cfg.internet_compute is False:
            print("    internet: compute nodes are air-gapped — jobs cannot install, download a model, or stream to wandb")
        if cfg.internet_login is False:
            print("    internet: the login node has none either — code and data must be staged from elsewhere")

        names = {name: _shown(name) for name in cfg.allocations}
        accounts = {name: _shown(alloc.account or "-") for name, alloc in cfg.allocations.items()}
        width_name = max((len(n) for n in names.values()), default=0)
        width_acct = max((len(a) for a in accounts.values()), default=0)
        for name, alloc in cfg.allocations.items():
            state = config.allocation_state(alloc, report.today)
            left = config.days_left(alloc, report.today)
            if alloc.ends is None:
                ends = "ends unknown"
            else:
                ends = f"ends {alloc.ends} ({left}d left)" if left is not None and left >= 0 else f"ended {alloc.ends}"
            if alloc.pool is not None:
                limit = f"pool {_shown(alloc.pool)}"
            elif alloc.limit is not None:
                limit = f"{alloc.limit:g} {_shown(alloc.units or '')}".rstrip()
            else:
                limit = "no limit"
            marker = "●" if alloc.current else "○"
            row = f"    {marker} {names[name]:<{width_name}}  {accounts[name]:<{width_acct}}  {limit:<14}  {ends}"
            if state not in ("active", "unknown"):
                row = f"{row}  [{state}]"
            # Grants usually own their own project directory; only say so when it differs.
            if alloc.fs_root and alloc.fs_root != cfg.fs_root:
                row = f"{row}  fs:{_shown(alloc.fs_root)}"
            print(row)

        # The keys the job-submission skill reads. Any other key the loader skipped is a typo, which
        # `hpc doctor` already reports as an unknown key.
        skill_keys = [_shown(key) for key in cfg.ignored_keys if key in config.LAUNCH_ONLY_KEYS]
        if skill_keys:
            print(c(f"    · keys only the job-submission skill reads, ignored here: {', '.join(skill_keys)}", "dim"))


def _print_findings(report: doctor.DoctorReport) -> None:
    counts = report.counts()
    print()
    if report.findings:
        print("findings:")
    for f in report.findings:
        where = _shown(f.cluster or "")
        if f.allocation:
            where = f"{where}/{_shown(f.allocation)}"
        message = _shown(f.message)
        line = f"  {_MARK[f.level]} {where}: {message}" if where else f"  {_MARK[f.level]} {message}"
        print(c(line, "dim") if f.level == doctor.NOTE else line)

    summary = f"{counts[doctor.HARD]} problem(s), {counts[doctor.WARN]} warning(s), {counts[doctor.NOTE]} note(s)"
    print()
    print(("✗ " if report.exit_code else "✓ registry consistent — ") + summary)


def _probe_contracts(args) -> tuple[list[tuple[str, str, str]], int]:
    """Live check of every server's budget contract (``doctor --probe``).

    The offline test fixtures freeze each site's output; when a center changes its quota tool the
    parsers keep passing offline while the live output no longer parses. This runs the real probes and
    grades each server: ok (QUOTA/POOLED/FAIRSHARE/DISK parsed), raw/none (no machine contract to
    check), broken (probe configured but its output no longer parses), unreachable (could not check).
    Returns (rows of (server, grade, detail), exit_code).

    Gated like every other probe, at the budget floor: run twice within ``budget_min_interval`` and
    the second grades what the first one stored instead of calling the site's quota tool again. A
    server marked out of service, and a cluster with no budget probe configured, is not probed: it
    gets a row saying so, which is not a failure.
    """
    cfgs = config.load_clusters()
    rows = [(cfg.name, "not probed", "out of service") for cfg in cfgs if config.is_disabled(cfg)]
    active = [cfg for cfg in cfgs if not config.is_disabled(cfg)]
    unprobed = [cfg for cfg in active if budget_probe.plan(cfg).command is None]
    rows += [(cfg.name, "none", "no budget probe configured") for cfg in unprobed]
    active = [cfg for cfg in active if cfg not in unprobed]
    if not active:
        return rows, 0
    outcome = refresh.run(
        active,
        {collect.BUDGET},
        policy=gate.Policy.explicit({collect.BUDGET}),
        batch=not _flag(args, "no_batch", False),
        cancel_event=threading.Event(),  # set by the collector on Ctrl-C, which `main` turns into exit 130
        **_time_limits(args),
    )
    worst = 0
    for s in outcome.snapshot.servers:
        if not s.reachable:
            rows.append((s.name, "unreachable", _shown(s.error or "could not check")))
            worst = max(worst, 2)
            continue
        status = (s.section_status or {}).get(collect.BUDGET)
        if status is not None and status.error and all(b.kind.value != "error" for b in s.budgets):
            # The probe failed and the row kept its last good numbers. Those are the cache's business;
            # this command is asked whether the contract holds now.
            rows.append((s.name, "BROKEN", _shown(status.error)))
            worst = max(worst, 2)
            continue
        for b in s.budgets:  # every grant is graded on its own — one broken join must not hide
            label = s.name if len(s.budgets) == 1 else f"{s.name}/{_shown(b.account or b.grant or '?')}"
            if b.kind is BudgetKind.FAIRSHARE:
                rows.append((label, "ok", f"fairshare={b.fairshare}"))
            elif b.kind is BudgetKind.POOLED:
                rows.append((label, "ok", f"used={b.used} unit={_shown(b.unit or '-')} pool={_shown(b.pool or '-')}"))
            elif b.kind in (BudgetKind.QUOTA, BudgetKind.DISK):
                rows.append((label, "ok", f"used={b.used} limit={b.limit} unit={_shown(b.unit or '-')}"))
            elif b.kind in (BudgetKind.RAW, BudgetKind.NONE):
                rows.append((label, b.kind.value, "no machine-readable contract to check"))
            else:
                detail = _shown(b.note) if b.note else _one_line(b.raw or "") or "probe output no longer parses"
                rows.append((label, "BROKEN", detail))
                worst = max(worst, 2)
    return rows, worst


def cmd_doctor(args) -> int:
    report = doctor.check()
    probe_rows: list[tuple[str, str, str]] = []
    probe_exit = 0
    if _flag(args, "probe", False):
        probe_rows, probe_exit = _probe_contracts(args)
    exit_code = max(report.exit_code, probe_exit)
    if _flag(args, "json", False):
        doc = report.to_json()
        if probe_rows:
            doc["probe"] = [{"server": n, "grade": g, "detail": d} for n, g, d in probe_rows]
        doc["exit_code"] = exit_code  # the process's own exit status, the probe's included
        # The whole document first: a value that cannot be written must not leave half of one on stdout.
        text = json.dumps(jsonout.finite_only(doc), indent=2, allow_nan=False)
        sys.stdout.write(text + "\n")
        return exit_code
    _print_inventory(report)
    _print_findings(report)
    if probe_rows:
        print()
        print("live budget contracts:")
        for name, grade, detail in probe_rows:
            quiet = grade in ("raw", "none", "not probed")
            mark = "✓" if grade == "ok" else ("·" if quiet else "✗")
            line = f"  {mark} {name:<12} {grade:<12} {detail}"
            print(c(line, "dim") if quiet else line)
    return exit_code


# --------------------------------------------------------------------------- example
def cmd_example(args) -> int:
    """Print a generic template or a site recipe exactly as shipped, so ``hpc example vega > ...`` is the
    whole onboarding step; ``--list`` names what exists, since site names cannot be guessed."""
    names = config.example_names()
    if args.list:
        width = max(len(name) for name in names)
        for name in names:
            print(f"{name:<{width}}  {config.example_description(name)}")
        return 0
    text = config.example_text(args.kind)
    if text is None:
        print(f"error: no template or site recipe named {args.kind!r} — known: {', '.join(names)}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


# --------------------------------------------------------------------------- probing commands
def _flag(args, name: str, default):
    """Read a flag that lives on the shared parent parser (absent unless actually given)."""
    return getattr(args, name, default)


def _time_limits(args) -> dict[str, float]:
    """``--timeout`` as the collector's two limits: one probe's timeout, and the deadline all probes of
    one server share. The deadline is the collector's default unless a longer timeout was asked for —
    a deadline under it would end the probe before the timeout the caller named."""
    timeout = _flag(args, "timeout", collect.DEFAULT_TIMEOUT_S)
    return {"timeout_s": timeout, "deadline_s": max(collect.DEFAULT_DEADLINE_S, timeout)}


def _select(server: str | None, kinds: tuple[Kind, ...] = (Kind.SLURM, Kind.BOX)) -> list[config.ClusterConfig]:
    """The servers a command runs against. Unknown name -> empty list.

    Order is clusters first, then workstations (each group alphabetical) — the reading order
    of the fleet table: the machines you queue on, then the ones you sit on.
    """
    clusters = config.load_clusters()
    if server:
        return [cl for cl in clusters if cl.name == server]
    return [cl for cl in clusters if cl.kind is Kind.SLURM and Kind.SLURM in kinds] + [
        cl for cl in clusters if cl.kind is Kind.BOX and Kind.BOX in kinds
    ]


class _NoDocument(Exception):
    """A probing command that cannot produce its view: ``code`` is stable, ``message`` is for a person."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _fail(args, code: str, message: str) -> int:
    """Report an error the way the caller reads output: a JSON object on stdout under ``--json``
    (a consumer parsing stdout gets a document either way), prose on stderr otherwise. Exit 1."""
    if _flag(args, "json", False):
        sys.stdout.write(json.dumps({"error": {"code": code, "message": message}}, indent=2, ensure_ascii=False) + "\n")
    else:
        print(f"error: {message}", file=sys.stderr)
    return 1


#: How a command names a kind of server: one of them, and several.
_KIND_NAMES = {
    Kind.SLURM: ("a SLURM cluster", "SLURM clusters"),
    Kind.BOX: ("a workstation", "workstations"),
}


def _no_servers(args, server: str | None) -> int:
    """The error of a command that has no server to run against. An empty registry and a typo are
    different problems: on a machine where the config directory was never set up, every command fails
    this way, and "no server matches None" sends you looking for a bug in your argument instead of at
    the missing registry."""
    known = ", ".join(cl.name for cl in config.load_clusters())
    if not known:
        return _fail(
            args,
            "no_clusters",
            "no servers configured — `hpc doctor` lists the directories that were searched;"
            " add a server with `hpc add NAME`, or start a file with `hpc example slurm`",
        )
    if server is None:
        return _fail(args, "no_server_of_kind", f"no server of this kind is configured — configured: {known}")
    return _fail(args, "unknown_server", f"no server matches {server!r} — configured: {known}")


class _Waiting:
    """``waiting: cluster-a, cluster-b`` — one stderr line, rewritten as servers answer, erased at the end.

    Only on a terminal: a pipe or a log file would keep every rewrite.
    """

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.pending: list[str] = []
        self.drawn = False

    def start(self, names: list[str]) -> None:
        self.pending = list(names)
        self._draw()

    def done(self, row: ServerSnapshot) -> None:
        if row.name in self.pending:
            self.pending.remove(row.name)
        self._draw()

    def _draw(self) -> None:
        if not self.enabled:
            return
        self.clear()
        if self.pending:
            width = shutil.get_terminal_size(fallback=(80, 24)).columns
            sys.stderr.write(ui.ellipsize("waiting: " + ", ".join(self.pending), width - 1))
            sys.stderr.flush()
            self.drawn = True

    def clear(self) -> None:
        if self.drawn:
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()
            self.drawn = False


def _strict_failed(snapshot: FleetSnapshot, scope: tuple[str, ...]) -> bool:
    """``--strict``: a requested server did not answer, or the last attempt at a requested section failed.
    A server marked out of service in its config is not asked and is not a failure."""
    for s in snapshot.servers:
        if s.status in OUT_OF_SERVICE:
            continue
        statuses = s.section_status or {}
        if not s.reachable or any(name in statuses and statuses[name].error for name in scope):
            return True
    return False


def _emit(
    args,
    snapshot: FleetSnapshot,
    render: Callable[[FleetSnapshot], str],
    header: str = "",
    *,
    scope: tuple[str, ...] = (),
    view: Callable[[FleetSnapshot], FleetSnapshot] | None = None,
) -> int:
    """Print the snapshot, narrowed by ``view`` for the text and the document alike, and return the
    exit code: 0, or 3 under ``--strict`` when something that was asked for and shown did not answer."""
    if view is not None:
        snapshot = view(snapshot)
    if _flag(args, "json", False):
        jsonout.write(snapshot)
    else:
        if header:
            print(header)
        text = render(snapshot)
        if text:
            print(text)
    return 3 if _flag(args, "strict", False) and _strict_failed(snapshot, scope) else 0


def _run(
    args,
    scope: tuple[str, ...],
    render: Callable[[FleetSnapshot], str],
    kinds: tuple[Kind, ...] = (Kind.SLURM, Kind.BOX),
    *,
    policy: gate.Policy | None = None,
    view: Callable[[FleetSnapshot], FleetSnapshot] | None = None,
) -> int:
    """Shared body of every probing command: pick servers, refresh what the gate allows, render.

    ``policy`` is for a command that asks for a section by name (``hpc budget``); the others make a
    general pass, and ``--max-age`` overrides either. ``view`` is ``_emit``'s.
    """
    server = getattr(args, "server", None)
    cfgs = _select(server, kinds)
    if not cfgs:
        return _no_servers(args, server)
    if server and cfgs[0].kind not in kinds:
        covered = " and ".join(_KIND_NAMES[kind][1] for kind in kinds)
        return _fail(
            args, "wrong_kind", f"{server} is {_KIND_NAMES[cfgs[0].kind][0]}, and `hpc {args.command}` covers {covered} only"
        )
    if getattr(args, "only_opted_in", False):
        cfgs = [cl for cl in cfgs if cl.node_overview is not None]
    if getattr(args, "all_partitions", False):
        # `hpc nodes NAME` on a cluster that never opted in: show its default partition only.
        cfgs = [_with_default_partition(cl) for cl in cfgs]

    names = [cl.name for cl in cfgs]
    if _flag(args, "cached", False):
        previous = _stored()
        if previous is None:
            return _fail(args, *_no_cache("hpc"))
        return _render_cached(args, previous, names, render, scope=scope, view=view)

    waiting = _Waiting(sys.stderr.isatty() and not _flag(args, "json", False))
    try:
        outcome = refresh.run(
            cfgs,
            scope,
            policy=_policy(args, policy, named=bool(server)),
            batch=not _flag(args, "no_batch", False),
            on_start=waiting.start,
            on_result=waiting.done,
            cancel_event=threading.Event(),  # set by the collector on Ctrl-C, which `main` turns into exit 130
            **_time_limits(args),
        )
    finally:
        waiting.clear()
    if outcome.warning:
        print(f"warning: {outcome.warning}", file=sys.stderr)
    if not outcome.probed and outcome.cached is not None:
        # The gate held every server: this is a cache read, and it says so the way --cached does.
        return _render_cached(args, outcome.cached, names, render, scope=scope, view=view)
    return _emit(args, outcome.snapshot, render, scope=scope, view=view)


def _stored() -> FleetSnapshot | None:
    """The stored snapshot, or ``None`` when there is none this version can read."""
    try:
        return cache.load_cache()
    except Exception:  # noqa: BLE001 — a damaged file the reader does not catch itself
        return None


def _no_cache(rerun: str) -> tuple[str, str]:
    """The error code and message of a ``--cached`` command with nothing to render: no cache file yet,
    or one this version cannot read (empty, cut off, an older schema, a different shape)."""
    path = cache.cache_path()
    if path.exists():
        return (
            "cache_unreadable",
            f"the cache file {_shown(path)} cannot be read by this version; run `hpc` to write a new one",
        )
    return "no_cache", f"no cached snapshot yet — run `{rerun}` once without --cached"


def _policy(args, policy: gate.Policy | None = None, *, named: bool = False) -> gate.Policy:
    """--max-age is "--cached, but only while it is worth it": one probe every N seconds, no matter
    how often the command is run (a shell prompt, a status bar). The gate's floor still applies, so
    ``--max-age 0`` asks for data as fresh as the floor allows, not for a probe on every call.

    ``named``: one server was named on the command line (``hpc cluster-a``). That is a person asking about
    that server, most likely right after renewing its certificate, so neither the failure backoff nor
    a local precheck that says the login has lapsed holds it — the floor still does. A fleet pass, the
    timer and anything with ``--max-age`` (a status bar naming one server) wait the backoff out and
    respect the precheck.
    """
    max_age = _flag(args, "max_age", None)
    if max_age is not None:
        return gate.Policy.max_age(max_age)
    chosen = policy or gate.Policy.general()
    return dataclasses.replace(chosen, bypass_backoff=True, override_lapsed=True) if named else chosen


def _render_cached(
    args,
    cached: FleetSnapshot,
    names: list[str],
    render: Callable[[FleetSnapshot], str],
    *,
    scope: tuple[str, ...] = (),
    view: Callable[[FleetSnapshot], FleetSnapshot] | None = None,
) -> int:
    """Render the stored snapshot — no ssh at all, and the file is left exactly as it was. The header
    counts the servers ``view`` keeps."""
    snapshot = cache.subset(cached, names)
    if not snapshot.servers:
        return _fail(args, "not_cached", f"nothing cached for {', '.join(names)} — run without --cached once")
    if view is not None:
        snapshot = view(snapshot)
    header = terminal.cached_header(snapshot, cache.age_s(snapshot))
    return _emit(args, snapshot, render, header=header, scope=scope)


def _with_default_partition(cfg: config.ClusterConfig) -> config.ClusterConfig:
    """A per-node table for a cluster with no ``node_overview:`` — its default partition only.

    A national system has far too many nodes to list, so this stays an explicit, per-invocation ask.
    """
    if cfg.node_overview is not None:
        return cfg
    return dataclasses.replace(cfg, node_overview=[cfg.default_partition] if cfg.default_partition else [])


def cmd_info(args) -> int:
    detail = getattr(args, "detail", False)
    return _run(args, collect.ALL_SECTIONS, lambda snap: terminal.render_overview(snap, detail=detail))


def cmd_jobs(args) -> int:
    limit = None if getattr(args, "all", False) else terminal.JOB_LIMIT
    return _run(args, (collect.JOBS, collect.GPUS), lambda snap: terminal.render_jobs(snap, limit=limit))


def cmd_nodes(args) -> int:
    # Without a named server, only the clusters that opted in have anything to show — probing the
    # rest would produce empty rows and a misleading "not probed" state.
    if not getattr(args, "server", None):
        if not config.load_clusters():
            return _no_servers(args, None)
        if not [cl for cl in _select(None, (Kind.SLURM,)) if cl.node_overview is not None]:
            message = (
                "no cluster has `node_overview:` enabled (add it to <name>.yaml for a small cluster "
                "you co-own, or name one cluster plus --all-partitions)"
            )
            if _flag(args, "json", False):  # a consumer asked for a document and there is none to give
                return _fail(args, "no_node_overview", message)
            print(message, file=sys.stderr)
            return 0
        args.only_opted_in = True
    elif not getattr(args, "all_partitions", False):
        named = [cl for cl in _select(args.server, (Kind.SLURM,)) if cl.kind is Kind.SLURM and cl.node_overview is None]
        if named:
            message = (
                f"{args.server} has no `node_overview:` in its cluster file, so its nodes are not listed; "
                f"`hpc nodes {args.server} --all-partitions` shows them once"
            )
            if _flag(args, "json", False):
                return _fail(args, "no_node_overview", message)
            print(message, file=sys.stderr)
            return 0
    return _run(args, (collect.NODES,), terminal.render_nodes, kinds=(Kind.SLURM,))


def cmd_gpus(args) -> int:
    return _run(args, (collect.GPUS,), terminal.render_gpus, kinds=(Kind.BOX,))


def _filter_account(snapshot: FleetSnapshot, account: str, declared: dict[str, str]) -> FleetSnapshot:
    """``--account``: a render-time view keeping only the servers that bill ``account``, each with
    only that account's budget rows.

    A view on purpose — every account was probed anyway (one call per cluster), so the cache
    keeps the full list and the flag only narrows what is shown.

    ``declared`` maps a server to the grant its cluster file declares for ``account``. Such a server
    is kept even with no budget row for the account (no budget probe, unreachable, or not probed since
    the grant was added): its rows that belong to no account are shown under that grant and account,
    or else an empty row is.
    """
    view = dataclasses.replace(snapshot)
    view.servers = []
    for s in snapshot.servers:
        kept = [b for b in s.budgets if b.account == account]
        if not kept and s.name in declared:
            grant = declared[s.name]
            unbilled = [b for b in s.budgets if b.account is None]
            kept = [dataclasses.replace(b, grant=b.grant or grant, account=account) for b in unbilled]
            kept = kept or [Budget(grant=grant, account=account)]
        if kept:
            view.servers.append(dataclasses.replace(s, budgets=kept))
    return view


def cmd_budget(args) -> int:
    account = getattr(args, "account", None)
    registry = config.load_clusters()
    declared = {cfg.name: grant for cfg in registry for grant, alloc in cfg.allocations.items() if alloc.account == account}

    def view(snap: FleetSnapshot) -> FleetSnapshot:
        narrowed = _filter_account(snap, account, declared)
        if not narrowed.servers:
            known = {alloc.account for cfg in registry for alloc in cfg.allocations.values() if alloc.account}
            known |= {b.account for s in snap.servers for b in s.budgets if b.account}
            listed = ", ".join(_shown(name) for name in sorted(known)) or "-"
            raise _NoDocument("unknown_account", f"no grant with account {account!r} — known accounts: {listed}")
        return narrowed

    # Asked for by name: the budget floor applies, not the 13 minutes a general pass leaves it alone.
    return _run(
        args,
        (collect.BUDGET,),
        terminal.render_budget,
        policy=gate.Policy.explicit({collect.BUDGET}),
        view=view if account else None,
    )


# --------------------------------------------------------------------------- html
def cmd_html(args) -> int:
    """Publish the fleet as a static page plus its plain-text sibling.

    The offline guard is the reason this does not just call ``_run``: a laptop off the VPN reaches
    nothing, and publishing a page of red rows would destroy the last good picture of the fleet on a
    machine that is not even able to look. So an all-unreachable run falls back to rendering the
    cache (marked stale), which is the same rule ``cache.store`` applies to the cache file itself.

    This is the systemd timer's path, and it is gated like every other: a tick that lands right
    after a manual ``hpc`` publishes the rows that run stored instead of probing them again.
    """
    path = Path(args.output).expanduser() if getattr(args, "output", None) else html.default_path()
    if path.suffix.lower() == ".txt":
        # The text copy is the page's path with `.txt`, so it would be written over the page.
        _subcommands(build_parser())["html"].error(
            f"-o {_shown(args.output)}: the plain-text copy is written beside the page as NAME.txt, so the page"
            " itself cannot end in .txt — name it NAME.html"
        )
    cfgs = _select(None)
    if not cfgs:
        return _no_servers(args, None)
    names = [cfg.name for cfg in cfgs]  # the cache keeps the rows of removed servers; the page does not
    stale, reused = False, None

    if _flag(args, "cached", False):
        previous = _stored()
        if previous is None:
            print(f"error: {_no_cache('hpc html')[1]}", file=sys.stderr)
            return 1
        snapshot, reused = cache.subset(previous, names), html.CACHED
        if not snapshot.servers:
            print(f"error: nothing cached for {', '.join(names)} — run `hpc html` once without --cached", file=sys.stderr)
            return 1
    else:
        outcome = refresh.run(
            cfgs,
            collect.ALL_SECTIONS,
            policy=_policy(args),
            batch=not _flag(args, "no_batch", False),
            cancel_event=threading.Event(),  # set by the collector on Ctrl-C, which `main` turns into exit 130
            **_time_limits(args),
        )
        if outcome.warning:
            print(f"warning: {outcome.warning}", file=sys.stderr)
        snapshot = outcome.snapshot
        if outcome.guarded and outcome.cached is not None:
            print("warning: no server answered — publishing the previous snapshot instead", file=sys.stderr)
            snapshot, stale = cache.subset(outcome.cached, names), True
        elif not any(decision.probe for decision in outcome.decisions.values()):
            reused = html.HELD  # every server was asked recently enough: the rows are the cache's, and the page says so

    html_path, txt_path = html.write(snapshot, path, stale=stale, reused=reused)
    source = f" from the cache — the data is {terminal.fleet_age(snapshot)}" if stale or reused else ""
    print(f"wrote {html_path} and {txt_path}{source}")
    return 0


# --------------------------------------------------------------------------- watch
def _interval_note(flag: str, asked: float, effective: dict[str, float]) -> str | None:
    """One line for a refresh interval the probe gate raises, naming what applies instead.

    ``effective`` is server name -> seconds between two probes of its queue or cards. ``None`` when
    the gate leaves the value alone, so the common case prints nothing.
    """
    groups: dict[float, list[str]] = {}
    for name, seconds in effective.items():
        if seconds > asked:
            groups.setdefault(seconds, []).append(name)
    if not groups:
        return None
    parts = "; ".join(f"{seconds:g} s for {', '.join(names)}" for seconds, names in sorted(groups.items()))
    return f"note: {flag} {asked:g} is shorter than the probe gate allows — effective interval: {parts}"


def cmd_watch(args) -> int:
    """The Textual dashboard. Textual is imported only here, so the other commands do not spend the time
    loading it."""
    if not sys.stdin.isatty() or not sys.stdout.isatty() or not sys.stderr.isatty():
        print(
            "error: hpc watch requires an interactive terminal; use `hpc`, `hpc -d`, or `hpc --json` instead",
            file=sys.stderr,
        )
        return 1
    if not os.environ.get("TERM") or os.environ.get("TERM") == "dumb":
        print("error: hpc watch needs screen controls; use `hpc`, `hpc -d`, or `hpc --json` instead", file=sys.stderr)
        return 1
    cfgs = _select(getattr(args, "server", None))
    if not cfgs:
        return _no_servers(args, getattr(args, "server", None))
    # The controller schedules through the gate, which raises an interval under a server's floor to
    # the floor. Said here, before the screen is taken over (the line is there again on exit).
    asked = gate.Policy({collect.JOBS: args.interval})
    note = _interval_note("--interval", args.interval, {cl.name: gate.interval(cl, collect.JOBS, asked) for cl in cfgs})
    if note:
        print(note, file=sys.stderr)
    try:
        from . import watch
    except ModuleNotFoundError as exc:  # an installation that lost Textual, a required dependency
        print(f"error: hpc watch cannot load its terminal interface ({exc}); reinstall hpc-compute", file=sys.stderr)
        return 1
    return watch.run_watch(cfgs, interval=args.interval, previous=_stored())


# --------------------------------------------------------------------------- serve
def cmd_serve(args) -> int:
    """Serve the cache over HTTP (``serve.py``); ``--refresh`` adds a loop that probes and republishes."""
    refresh_s = args.refresh
    if refresh_s > 0:
        # The loop makes general passes, so a server is asked at most once per general interval
        # whatever --refresh says; the loop itself need not wake more often than the shortest of them.
        general = gate.Policy.general()
        effective = {cl.name: max(refresh_s, gate.interval(cl, collect.JOBS, general)) for cl in config.load_clusters()}
        note = _interval_note("--refresh", refresh_s, effective)
        if note:
            print(note, file=sys.stderr)
        refresh_s = max(refresh_s, min(effective.values(), default=refresh_s))
    return serve.main(bind=args.bind, port=args.port, refresh=refresh_s)


# --------------------------------------------------------------------------- add
def _report_doctor(directory: Path, name: str) -> int:
    """Check what was just written: a config file is only worth anything if it loads and passes."""
    report = doctor.check(directory)
    findings = [f for f in report.findings if f.cluster == name]
    print()
    if findings:
        print("doctor:")
        for f in findings:
            print(f"  {_MARK[f.level]} {_shown(f.message)}")
    else:
        print("doctor: ✓ no findings")
    return 2 if any(f.level in (doctor.HARD, doctor.WARN) for f in findings) else 0


def _detect(alias: str, args) -> tuple[add.Detected | None, ssh.ProbeResult]:
    """``add.detect`` in a worker thread. Ctrl-C reaches only this thread; it sets the event that
    stops the ssh call, which would otherwise run on to its timeout, and then ends the command."""
    cancel = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(add.detect, alias, timeout=_flag(args, "timeout", collect.DEFAULT_TIMEOUT_S), cancel_event=cancel)
        try:
            return future.result()
        except KeyboardInterrupt:
            cancel.set()
            raise


def _quoted(value: object) -> str:
    """``value`` as an error message quotes it: its repr, cut to one line of at most 80 characters."""
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _name_problem(name: str) -> str | None:
    """Why ``name`` cannot be a server name (it is also the name of the file written), or ``None``."""
    if config.valid_name(name):
        return None
    return (
        f"{_quoted(name)} cannot be a server name: it is also the name of its file, so use letters, digits"
        " and . _ - only, starting with a letter or digit"
    )


def _declared_elsewhere(name: str, directory: Path) -> Path | None:
    """The loaded cluster file that already declares the server ``name``, or ``None``. The file this
    command would write, ``directory/NAME.yaml``, does not count: ``hpc add`` refuses it on its own,
    and ``--from-skill`` checks it for drift."""
    target = (directory / f"{name}.yaml").resolve()
    loaded = config.load_clusters() + (config.load_clusters(directory) if directory.is_dir() else [])
    for cfg in loaded:
        if cfg.name == name and cfg.source is not None and Path(cfg.source).resolve() != target:
            return Path(cfg.source)
    return None


def _name_taken(name: str, directory: Path) -> bool:
    """Print the error and return ``True`` when another cluster file already declares ``name``."""
    owner = _declared_elsewhere(name, directory)
    if owner is None:
        return False
    print(f"error: {_shown(owner)} already declares a server named {name!r} — pick another name", file=sys.stderr)
    return True


def cmd_add(args) -> int:
    """Onboard a server, from a live ssh probe or from the job-submission skill's cluster file (or both).

    Everything that can be checked offline is checked before anything is probed or written.
    """
    if not args.name and not args.from_skill:
        _subcommands(build_parser())["add"].error("a NAME is needed (or --from-skill PATH to take it from that file)")
    problem = None if args.name is None else _name_problem(args.name)
    if problem is None and args.ssh is not None and not config.SSH_ALIAS_RE.fullmatch(args.ssh):
        problem = (
            f"--ssh {_quoted(args.ssh)} is not a usable ssh alias (letters, digits and . _ @ - only, not starting with '-')"
        )
    if problem is None:
        try:
            directory = add.target_dir()
        except add.TargetDirError as exc:
            problem = str(exc)
    if problem is not None:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    if args.from_skill:
        return cmd_add_from_skill(args, directory)
    return cmd_add_probed(args, directory)


def cmd_add_from_skill(args, directory: Path) -> int:
    """Import a cluster from the job-submission skill's cluster file — offline, unless --ssh asks for
    a probe too.

    Three outcomes: the target does not exist (write it), it exists and ``--force`` was given
    (overwrite it), or it exists and this is a drift check — the two cluster files are compared field
    by field and nothing is written. Exit 2 on drift, matching ``hpc doctor``'s convention.
    """
    try:
        skill = skillimport.read_skill(Path(args.from_skill).expanduser())
    except skillimport.SkillFileError as exc:
        print(f"error: {_shown(str(exc))}", file=sys.stderr)
        return 1
    problem = None if args.name or skill.name is None else _name_problem(skill.name)
    if problem is not None:
        print(
            f"error: {_shown(skill.path)}: {problem}. Pass one: `hpc add NAME --from-skill {_shown(args.from_skill)}`",
            file=sys.stderr,
        )
        return 1
    name = args.name or skill.name
    if name and _name_taken(name, directory):
        return 1

    detected = None
    if args.ssh:
        # Both sources asked for: the probe fills the gaps the skill's cluster file leaves, and every
        # disagreement is printed below rather than resolved in silence.
        print(f"probing {args.ssh} …")
        detected, res = _detect(args.ssh, args)
        if detected is None:
            print(
                f"warning: ssh {args.ssh} failed ({_shown(res.error_line or 'no output')}) — importing from the file alone",
                file=sys.stderr,
            )

    try:
        mapped = skillimport.map_skill(skill, name=args.name, ssh_override=args.ssh, det=detected)
    except skillimport.SkillFileError as exc:
        print(f"error: {_shown(str(exc))}", file=sys.stderr)
        return 1

    print(f"importing {mapped.name} from {_shown(skill.path)}")
    for note in mapped.notes:
        print(c(f"  {_shown(note)}", "dim"))
    for line in mapped.differences:
        print(f"  {_shown(line)}")
    if mapped.ignored_keys:
        keys = ", ".join(_shown(key) for key in mapped.ignored_keys)
        print(c(f"  keys only the job-submission skill reads, ignored here: {keys}", "dim"))
    if mapped.ssh_todo:
        print(f"warning: ssh — {_shown(mapped.ssh_todo)}", file=sys.stderr)

    path = directory / f"{mapped.name}.yaml"
    if path.exists() and not getattr(args, "force", False):
        return _report_drift(mapped, path)

    directory.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    add.write_file(path, skillimport.generate_yaml(mapped))
    print(f"{'overwrote' if existed else 'wrote'} {_shown(path)}")
    return _report_doctor(directory, mapped.name)


def _report_drift(mapped: skillimport.Mapped, path: Path) -> int:
    """The skill's cluster file against this tool's, field by field. Nothing is written — `--force`
    is the way to overwrite.

    The existing file is found by its path, not by its name: a file that declares another ``name:`` is
    still the file this import would replace, and the difference shows as a ``name`` row."""
    cfgs = [cl for cl in config.load_clusters(path.parent) if cl.source is not None and Path(cl.source) == path]
    if not cfgs or cfgs[0].error:
        reason = _shown(cfgs[0].error) if cfgs else "it is not read as a cluster file"
        print(f"error: {_shown(path)} exists but does not load ({reason}) — fix it (see `hpc doctor`) first", file=sys.stderr)
        return 1
    report = skillimport.drift(mapped, cfgs[0])
    print()
    print(f"drift check against {_shown(path)} (nothing written; --force overwrites):")
    for row in report.rows:
        print(f"  {_shown(row.line())}")
    if report.silent:
        silent = ", ".join(_shown(key) for key in report.silent)
        print(c(f"  · the skill's cluster file has no value for: {silent} — not counted as drift", "dim"))
    print()
    print(f"✗ {len(report.rows)} field(s) differ" if report.rows else "✓ the two cluster files agree on every mapped field")
    return report.exit_code


def cmd_add_probed(args, directory: Path) -> int:
    """SSH-detect a new server, write its YAML, then check and probe what was written."""
    name, alias = args.name, args.ssh or args.name
    path = directory / f"{name}.yaml"
    if path.exists():
        print(f"error: {_shown(path)} already exists — edit it (or `hpc doctor`), or pick another name", file=sys.stderr)
        return 1
    if _name_taken(name, directory):
        return 1

    print(f"probing {alias} …")
    detected, res = _detect(alias, args)
    if detected is None:
        print(f"error: ssh {alias} failed — {_shown(res.error_line or 'no output')}", file=sys.stderr)
        print(
            f"hint: `ssh {alias} true` must work non-interactively. Add a Host block for {alias!r} to "
            "~/.ssh/config (with ProxyJump/IdentityFile as the site needs), then run this again.",
            file=sys.stderr,
        )
        return 1

    kind = "workstation" if detected.is_box else "SLURM cluster"
    bits = [f"detected: {kind}", f"$HOME {_shown(detected.home or '?')}"]
    if detected.accounts:
        bits.append(f"accounts {', '.join(_shown(account) for account in detected.accounts)}")
    if detected.partitions:
        bits.append(f"{len(detected.partitions)} partition(s)")
    if detected.gpus:
        bits.append(_shown(add.gpu_summary(detected.gpus)))
    print("  " + " · ".join(bits))

    directory.mkdir(parents=True, exist_ok=True)
    add.write_file(path, add.generate_yaml(name, alias, detected))
    print(f"wrote {_shown(path)}")

    # Check and exercise what was just written: a config file is only worth anything if it loads,
    # passes the offline checks and produces a real row.
    exit_code = _report_doctor(directory, name)

    (cfg,) = [cl for cl in config.load_clusters(directory) if cl.source is not None and Path(cl.source) == path]
    if cfg.error:  # `doctor:` above names the reason, and there is nothing a probe could use
        return exit_code
    # Through the probe gate like every other status probe, so the new row lands in the cache and a
    # following `hpc` within the floor does not log in again.
    outcome = refresh.run(
        [cfg],
        collect.ALL_SECTIONS,
        policy=_policy(args, named=True),
        cancel_event=threading.Event(),  # set by the collector on Ctrl-C, which `main` turns into exit 130
        **_time_limits(args),
    )
    if outcome.warning:
        print(f"warning: {outcome.warning}", file=sys.stderr)
    print()
    print(terminal.render_overview(outcome.snapshot))
    return exit_code


# --------------------------------------------------------------------------- plumbing
#: The longest wait a flag may ask for, in seconds (a week): a probe timeout, a refresh interval.
LONGEST_WAIT_S = 7 * 24 * 3600.0


def _seconds(*, zero: bool, longest: float = math.inf):
    """Argparse type for a number of seconds: finite, above 0 (or from 0 when ``zero``), at most ``longest``."""
    floor = "0 or more" if zero else "more than 0"
    ceiling = f" and at most {longest:g}" if math.isfinite(longest) else ""

    def parse(value: str) -> float:
        try:
            number = float(value)
        except ValueError:
            number = math.nan
        if not math.isfinite(number) or number < 0 or (number == 0 and not zero) or number > longest:
            raise argparse.ArgumentTypeError(f"must be a number of seconds, {floor}{ceiling}, not {value!r}")
        return number

    return parse


def _port(value: str) -> int:
    """Argparse type for a TCP port: 0 (any free port) to 65535."""
    try:
        port = int(value)
    except ValueError:
        port = -1
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"must be a port number from 0 to 65535 (0: any free port), not {value!r}")
    return port


#: The flags several commands share. Each command takes only those it acts on (``_add_shared``).
_SHARED: dict[str, tuple[tuple[str, ...], dict]] = {
    "color": (
        ("--color",),
        dict(
            choices=("auto", "always", "never"),
            help="color the output: always, never, or auto (the default): color when FORCE_COLOR is set, else none "
            "when NO_COLOR is set, else only on a terminal",
        ),
    ),
    "json": (("--json",), dict(action="store_true", help="print JSON instead of text")),
    "strict": (
        ("--strict",),
        dict(
            action="store_true",
            help="exit 3 when a requested server is unreachable or a requested section's last attempt failed",
        ),
    ),
    "timeout": (
        ("--timeout",),
        dict(
            type=_seconds(zero=False, longest=LONGEST_WAIT_S),
            metavar="SECS",
            help=f"time limit of one probe (default {collect.DEFAULT_TIMEOUT_S:g} s); all probes of one server share "
            f"{collect.DEFAULT_DEADLINE_S:g} s, or SECS when that is longer",
        ),
    ),
    "cached": (
        ("--cached",),
        dict(action="store_true", help="show the last snapshot stored on disk instead of probing (no ssh at all)"),
    ),
    "max_age": (
        ("--max-age",),
        dict(
            type=_seconds(zero=True),
            metavar="SECS",
            help="reuse anything attempted less than SECS ago (a server is never asked more often than its minimum "
            f"interval allows: by default {config.SLURM_MIN_INTERVAL_S:g} s for a cluster, "
            f"{config.BOX_MIN_INTERVAL_S:g} s for a workstation)",
        ),
    ),
    "no_batch": (
        ("--no-batch",),
        dict(
            action="store_true",
            help="one ssh call per probe instead of one per server, for a site that rejects the combined command",
        ),
    ),
}


def _add_shared(parser: argparse.ArgumentParser, *names: str, note: str = "") -> None:
    """Add the shared flags ``names`` to one command. ``note`` is appended to each help text (doctor's
    probing flags act only with ``--probe``). Defaults are left out of the namespace, so code shared by
    several commands reads a flag with ``_flag``."""
    for name in names:
        flags, spec = _SHARED[name]
        parser.add_argument(*flags, default=argparse.SUPPRESS, **dict(spec, help=spec["help"] + note))


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """The command name -> its parser, as ``build_parser`` registered them."""
    actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]  # noqa: SLF001
    return dict(actions[0].choices) if actions else {}


def _options_with_a_value(parser: argparse.ArgumentParser) -> set[str]:
    """Every option string, of any command, that takes the next token as its value (``--timeout 5``)."""
    return {
        flag
        for command in _subcommands(parser).values()
        for action in command._actions  # noqa: SLF001
        if action.nargs != 0
        for flag in action.option_strings
    }


def with_default_command(argv: list[str], parser: argparse.ArgumentParser | None = None) -> list[str]:
    """``argv`` with the command first. ``hpc``, ``hpc vega`` and ``hpc -d --json`` mean the fleet
    view (``info``), and a flag written before the command is that command's flag: ``hpc --json budget``
    is ``hpc budget --json``. Only ``-h``, ``--help`` and ``--version`` on their own are left to the
    top-level parser; ``hpc -d -h`` is the overview's help."""
    parser = parser or build_parser()
    commands, takes_value = _subcommands(parser), _options_with_a_value(parser)
    first, value_next = None, False
    for index, token in enumerate(argv):
        if value_next:
            value_next = False
        elif token.startswith("-") and token != "-":
            value_next = token in takes_value  # `--timeout=5` is one token and needs no skip
        else:
            first = index
            break
    if first is not None and argv[first] in commands:
        return [argv[first], *argv[:first], *argv[first + 1 :]]
    if argv and all(token in ("-h", "--help", "--version") for token in argv):
        return list(argv)
    return ["info", *argv]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hpc",
        usage="hpc [COMMAND] [SERVER] [options]",
        description="Read-only status of an HPC fleet. Never submits, cancels or transports anything.",
        epilog="Without a command, hpc shows the fleet overview: `hpc` for every server, `hpc SERVER` (a bare "
        "server name) for one, `hpc -d` with a row per job and per node. A command's flags may come before "
        "or after it (`hpc --json budget`); `hpc COMMAND -h` lists them.",
    )
    parser.add_argument("--version", action="version", version=f"hpc {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", prog="hpc")

    probing = ("color", "json", "strict", "timeout", "cached", "max_age", "no_batch")

    p_info = sub.add_parser("info", help="fleet overview (the default command: `hpc`, `hpc SERVER`, `hpc -d`)")
    p_info.add_argument("server", nargs="?", help="limit to one server")
    p_info.add_argument("-d", "--detail", action="store_true", help="add a row per job and per node, and every grant")
    _add_shared(p_info, *probing)
    p_info.set_defaults(func=cmd_info)

    p_jobs = sub.add_parser("jobs", help="your jobs and GPU processes")
    p_jobs.add_argument("server", nargs="?", help="limit to one server")
    p_jobs.add_argument("--all", action="store_true", help=f"every job, not just the first {terminal.JOB_LIMIT} per server")
    _add_shared(p_jobs, *probing)
    p_jobs.set_defaults(func=cmd_jobs)

    p_nodes = sub.add_parser("nodes", help="per-node occupancy for clusters that opted in")
    p_nodes.add_argument("server", nargs="?", help="limit to one SLURM cluster")
    p_nodes.add_argument(
        "--all-partitions",
        action="store_true",
        help="for a cluster with no `node_overview:`, show its default partition anyway",
    )
    _add_shared(p_nodes, *probing)
    p_nodes.set_defaults(func=cmd_nodes)

    p_gpus = sub.add_parser("gpus", help="cards and processes on the workstations")
    p_gpus.add_argument("server", nargs="?", help="limit to one workstation")
    _add_shared(p_gpus, *probing)
    p_gpus.set_defaults(func=cmd_gpus)

    p_budget = sub.add_parser("budget", help="what is left to spend, per server")
    p_budget.add_argument("server", nargs="?", help="limit to one server")
    p_budget.add_argument(
        "--account",
        help="show only the grants billed to this SLURM account (default: every grant in the cluster files)",
    )
    _add_shared(p_budget, *probing)
    p_budget.set_defaults(func=cmd_budget)

    p_doctor = sub.add_parser("doctor", help="offline check of the cluster files and this machine's setup, plus an inventory")
    p_doctor.add_argument(
        "--probe",
        action="store_true",
        help="also run every configured budget probe and check that its output still has the "
        "account=... used=... form (worth doing after a site's maintenance, when a quota tool may have changed)",
    )
    _add_shared(p_doctor, "color", "json")
    _add_shared(p_doctor, "timeout", "no_batch", note=" (with --probe)")
    p_doctor.set_defaults(func=cmd_doctor)

    p_html = sub.add_parser("html", help="publish the fleet as a static HTML page and a plain-text copy")
    p_html.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help=f"where to write the page (default {html.default_path()}; the .txt copy goes beside it)",
    )
    _add_shared(p_html, "color", "timeout", "cached", "max_age", "no_batch")
    p_html.set_defaults(func=cmd_html)

    p_serve = sub.add_parser("serve", help="serve the cache over HTTP (no probing of its own; binds 127.0.0.1 by default)")
    p_serve.add_argument("--bind", default="127.0.0.1", metavar="ADDR", help="address to bind (default 127.0.0.1)")
    p_serve.add_argument(
        "--port",
        type=_port,
        default=serve.DEFAULT_PORT,
        metavar="N",
        help=f"TCP port (default {serve.DEFAULT_PORT}; 0: any free port)",
    )
    p_serve.add_argument(
        "--refresh",
        type=_seconds(zero=True, longest=LONGEST_WAIT_S),
        default=0,
        metavar="SECS",
        help="every SECS seconds, probe the servers that are due, update the cache and rewrite the HTML page (default 0: off)",
    )
    _add_shared(p_serve, "color")
    p_serve.set_defaults(func=cmd_serve)

    p_watch = sub.add_parser(
        "watch", help="interactive fleet dashboard: starts from the cache and keeps probing (needs a terminal)"
    )
    p_watch.add_argument("server", nargs="?", help="limit the dashboard to one server")
    p_watch.add_argument(
        "--interval",
        type=_seconds(zero=False, longest=LONGEST_WAIT_S),
        default=60.0,
        metavar="SECS",
        help="seconds between two refreshes (default 60)",
    )
    _add_shared(p_watch, "color")
    p_watch.set_defaults(func=cmd_watch)

    p_add = sub.add_parser(
        "add", help="add a server: ask it over ssh what it is, write its cluster file, check it and probe it once"
    )
    p_add.add_argument(
        "name",
        nargs="?",
        help="server name (also the file name, and the ssh alias unless --ssh says otherwise); "
        "optional with --from-skill, which carries a name",
    )
    p_add.add_argument("--ssh", metavar="ALIAS", help="~/.ssh/config alias to probe (default: NAME)")
    p_add.add_argument(
        "--from-skill",
        metavar="PATH",
        help="instead of probing, import PATH, a cluster file of the job-submission skill `slurm-experiments` (a "
        "separate Claude Code skill for submitting SLURM jobs; hpc works without it). Offline; add --ssh to merge "
        "in a live probe. "
        "If the target file already exists this becomes a drift check.",
    )
    p_add.add_argument(
        "--force",
        action="store_true",
        help="with --from-skill: overwrite the existing file instead of reporting drift",
    )
    _add_shared(p_add, "color", "timeout")
    p_add.set_defaults(func=cmd_add)

    p_example = sub.add_parser(
        "example", help="print a commented YAML template for a new server, or a ready recipe for a known site"
    )
    # No argparse `choices`: the site names come from package data, and an unknown one gets this CLI's
    # own error line with the known names rather than argparse's usage dump and exit 2.
    p_example.add_argument(
        "kind",
        nargs="?",
        default="slurm",
        metavar="NAME",
        help="slurm (the default) or box for a generic template of a SLURM cluster or a workstation, "
        "or a site name (see --list)",
    )
    p_example.add_argument("--list", action="store_true", help="list the templates and site recipes, one per line")
    _add_shared(p_example, "color")
    p_example.set_defaults(func=cmd_example)

    return parser


def _discard_stdout() -> None:
    """Point stdout at /dev/null: its reader has gone, and the interpreter's last flush of what is still
    buffered would otherwise fail again and print "Exception ignored"."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError):  # no file descriptor behind stdout (a test's capture)
        pass


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit code. Covers the whole run: an interrupt is 130 wherever it
    lands, and a reader that stops reading (``hpc doctor | head``) ends the run quietly with 141."""
    args = None
    try:
        parser = build_parser()
        args = parser.parse_args(with_default_command(list(sys.argv[1:] if argv is None else argv), parser))
        # Color is decided once, here: every renderer below asks `ui.use_color()` and no other module
        # looks at a TTY or an environment variable.
        ui.set_color_mode(_flag(args, "color", "auto"))
        if not getattr(args, "func", None):
            parser.print_help(sys.stderr)
            print("\nerror: no command given", file=sys.stderr)
            return 1
        try:
            code = args.func(args)
        except _NoDocument as exc:
            code = _fail(args, exc.code, exc.message)
        except BrokenPipeError:
            raise
        except Exception as exc:  # noqa: BLE001 — a tool crash is exit 1, distinct from findings (2)
            code = _fail(args, "internal", f"{type(exc).__name__}: {exc}")
        sys.stdout.flush()  # a reader that has gone is noticed here, not in the interpreter's last flush
        return code
    except KeyboardInterrupt:
        return 130  # the shell's code for SIGINT; the collector has already stopped its ssh calls
    except BrokenPipeError:
        _discard_stdout()
        return 141  # 128 + SIGPIPE: what a shell reports for a writer whose reader went away
