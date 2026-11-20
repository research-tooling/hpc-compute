# hpc-compute (`hpc`)

[![CI](https://github.com/research-tooling/hpc-compute/actions/workflows/ci.yml/badge.svg)](https://github.com/research-tooling/hpc-compute/actions/workflows/ci.yml)

`hpc` answers three questions about the machines you compute on: what is running, what is free, and
what is left to spend, so you can see where your next run should go. It covers SLURM clusters and
shared GPU workstations, connects over plain ssh, and needs nothing installed on the remote side
except `bash` (see [the probes](docs/configuration.md#adding-a-server-hpc-add)).
It only observes: its own queries never submit, cancel or change anything on a server. It does write local
files: the cluster file that `hpc add` creates, the page that `hpc html` writes, and the cache and
budget history under `~/.local/state/compute/`. It is safe to run at any moment.

Cluster files are code. A cluster file's `budget_probe` and `budget_cmd` run as written, in a shell
on the server (or on this machine for a `local: true` file). Use only cluster files you wrote or
trust, and take a shared directory of them (`install.sh --clusters DIR`) only from a source you
trust. [SECURITY.md](SECURITY.md) lists what `hpc` runs and writes.

![hpc overview](docs/img/overview.svg)

One row per server: your jobs, the free GPUs, the budget that is left and when the grant ends.

## Quick start

1. Install (Python 3.11 or newer).

   ```sh
   uv tool install git+https://github.com/research-tooling/hpc-compute
   ```

   `pipx install git+https://github.com/research-tooling/hpc-compute` works too. From a checkout you
   edit, `./install.sh` installs it as an editable tool and can set up other machines and the
   snapshot timer; see [docs/publishing.md](docs/publishing.md#installing-on-another-machine-installsh).

2. Add a server. It needs an ssh alias in `~/.ssh/config` that logs in without a prompt; check that
   first. `hpc add` asks the server over ssh what it is and writes its cluster file.

   ```sh
   ssh mycluster true
   hpc add mycluster
   ```

3. Look.

   ```sh
   hpc            # the overview
   hpc -d         # with the first jobs of each server, the node tables and every grant
   hpc watch      # interactive dashboard in the terminal
   ```

Each server is one YAML file, its cluster file, in `~/.config/compute/clusters/<name>.yaml`
(`$COMPUTE_CONFIG_DIR` replaces that directory; `XDG_CONFIG_HOME` is not read).
`hpc doctor` checks the cluster files and this machine's setup offline, without connecting to any
server. It does not check that the ssh alias exists in `~/.ssh/config`: run `ssh ALIAS true` for
that. It reports a `YOUR-...` placeholder only where a YAML key or value holds one, not in a comment,
so a placeholder that appears only in a comment of a site recipe (`YOUR-USER` and `YOUR-KEY` in the
MUSICA recipes, in the certificate command) is for you to read at the top of the file.

## A cluster file

```yaml
name: mycluster
scheduler: slurm            # `none` for a workstation
ssh: mycluster              # an alias from ~/.ssh/config
allocations:                # the grants on this cluster
  main:
    account: my-slurm-account
    limit: 1000             # optional
    units: node-h           # optional
    ends: 2027-07-31        # optional
```

Every key is optional: `ssh` defaults to the server's name and `scheduler` to `slurm`. A missing key
makes the display thinner, never an error. [docs/configuration.md](docs/configuration.md) describes
every key.

## Site recipes

Ready-made files exist for seven SLURM clusters at five European HPC centers (Meluxina, Deucalion, Vega,
Discoverer, and the three MUSICA sites in Vienna, Innsbruck and Linz), in `src/compute/sites/`. Each
marks what you must fill in with a `YOUR-...` placeholder (`YOUR-PROJECT` in all of them) and lists
its placeholders in the comment at the top of the file; `hpc doctor` reports each one still left.

```sh
hpc example --list
mkdir -p ~/.config/compute/clusters
hpc example meluxina > ~/.config/compute/clusters/meluxina.yaml
hpc example slurm      # generic template for any SLURM cluster
hpc example box        # generic template for a workstation
```

Every computing center has its own quota tool, so the budget is a one-line shell command in the
cluster file, `budget_probe`, that prints `account=<name> used=<n> limit=<n> unit=<s>`. Supporting a
new site means writing that line; see [the budget_probe contract](docs/configuration.md#the-one-site-specific-piece-budget_probe).

## Commands

```
hpc [SERVER] [-d]                  overview: jobs, free capacity, budgets, alerts
hpc jobs   [SERVER] [--all]        your jobs, and your processes on workstations
hpc nodes  [CLUSTER]               per-node occupancy of clusters with `node_overview:`
hpc gpus   [WORKSTATION]           cards and processes on the workstations
hpc budget [SERVER] [--account A]  what is left to spend, per grant
hpc watch  [SERVER] [--interval SECS]   interactive dashboard (default: every 60 seconds)
hpc doctor [--probe]               offline check of the cluster files and this machine, plus an
                                   inventory of servers and grants (--probe runs the budget probes)
hpc example [NAME] [--list]        print a commented template (slurm, box) or a site recipe
hpc add NAME [--ssh ALIAS]         detect a server over ssh, write its cluster file, check and probe it
hpc html [-o PATH]                 write the fleet as a static HTML page and a plain-text copy
hpc serve [--bind ADDR] [--port N] [--refresh SECS]   serve the cache over HTTP
```

An argument that is not a command is read as a server name, so `hpc mycluster` is the overview of
one server. The overview and `jobs`, `nodes`, `gpus` and `budget` also take `--json`, `--strict`,
`--timeout SECS`, `--cached`, `--max-age SECS` and `--no-batch`, and every command takes
`--color auto|always|never`. A command's flags may stand before or after it (`hpc --json budget`);
`hpc COMMAND -h` lists them. [docs/reference.md](docs/reference.md) covers the flags and the output
in full; [docs/publishing.md](docs/publishing.md) covers the HTML page, the timer and `hpc serve`.

![hpc watch](docs/img/watch.svg)

## How often it logs in

Each pass makes one ssh round-trip per server, and the results are cached. A bare `hpc`, the timer
and `hpc serve --refresh` ask a cluster's queue at most once a minute and its budget every 13
minutes; anything newer is shown from the cache with its age. With the default settings no command
asks a cluster's queue more often than every 30 seconds. A server whose login is denied is left
alone for 15, then 30, then 60 minutes, which keeps repeated failed logins, the thing a login
node's ban rule counts, to a few an hour. The details are in
[the probe gate](docs/reference.md#the-probe-gate).

## Reading the overview

| Column | Meaning |
|---|---|
| STATUS | `online`, `unreachable`, `login needed` (a login was denied or has lapsed), or `config` (marked out of service in its cluster file) |
| AGE | how old the oldest data in the row is; `!` means the latest refresh failed |
| RUN | your running jobs |
| PEND | your pending jobs |
| NEXT | soonest expected start of a pending job (`~2h00m`); without a scheduler estimate, when the first running job in its partition is due to end (`slot~2h00m`) |
| FREE CAPACITY | free GPUs on a cluster with `node_overview:`, idle nodes on such a cluster without GPUs, free GPU memory on a workstation; `n/a` on a cluster without `node_overview:` |
| REMAINING | budget left on the grant(s), the fairshare factor, or the free disk on a workstation |
| ENDS | the nearest end date among the live grants |

FREE CAPACITY and REMAINING lead with a bar of the share that is left: full only when everything is
free or unspent, empty only when nothing is, and colored by how serious the state is. Alerts are
printed above the table, most serious first, marked `✗` critical, `⚠` warning and `·` note.
[Reading the views](docs/reference.md#reading-the-views) has the rest.

## Used by hpc-experiments

The companion repository [hpc-experiments](https://github.com/research-tooling/hpc-experiments)
reads `hpc info --cached --json` (schema version 3) for the cluster-choice table of
`rx.py where`, and runs a live `hpc info --json` once when that snapshot is stale. `hpc` itself never launches anything.

## Claude Code skill

The repository also ships a [Claude Code](https://code.claude.com/docs) skill, packaged as a plugin
in `plugins/hpc-compute/`. It teaches Claude to answer questions such as "is anything free?" or
"how much budget is left?" with `hpc`, and to read the output correctly: which wait figures are
estimates, what a budget cell means on a server with several grants, and when a "will wait forever"
alert is only a cap on concurrent jobs. The skill is read-only like the tool. Install it in one of
two ways:

```sh
claude plugin marketplace add research-tooling/hpc-compute
claude plugin install hpc-compute@hpc-compute

# or, on Claude Code 2.1.275 or later, in one step from inside Claude Code:
/plugin install hpc-compute --marketplace research-tooling/hpc-compute
```

The plugin contains only the skill, so install `hpc` itself as in the quick start.

## Development

```sh
uv run --group dev pytest
uvx ruff@0.17.5 check --select E9,F .   # the lint step CI runs: syntax errors and pyflakes
sh -n install.sh                         # CI also checks the installer's syntax
```

CI runs the tests on Python 3.11, 3.12 and 3.13. The test fixtures are redacted recordings of real
cluster output, in which the names of non-public machines are replaced by invented ones. Site
recipes are welcome as contributions: a recipe is one YAML file in `src/compute/sites/`.

## License

MIT, see [LICENSE](LICENSE).
