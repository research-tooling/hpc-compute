# Configuration

Each server `hpc` knows about is described by one YAML file, its cluster file. This page covers
where those files live, how to write one, and every key the tool reads. `hpc example slurm` and
`hpc example box` print commented templates, for a SLURM cluster and for a workstation (a server
without a scheduler), that explain the same keys inline.

## Where cluster files live

Cluster files live in the first of these directories that exists. Directories are never merged, so
the registry, the directory of cluster files, is always one place:

1. `$COMPUTE_CONFIG_DIR`
2. `~/.config/compute/clusters/` (in the home directory; `$XDG_CONFIG_HOME` is not read)

A file is named after its server: `~/.config/compute/clusters/mycluster.yaml` holds
`name: mycluster`. Only files whose names end in `.yaml` are read. A file whose name starts with `_`
(`_notes.yaml`) is skipped without a word, which is the way to keep a file in the directory without
loading it. `hpc doctor` warns about any other file that is not read: one ending in `.yml`, `.YAML`
or another spelling than `.yaml`, and one whose name before `.yaml` cannot be a server name (a
server name is letters, digits, `.`, `_` and `-`, starting with a letter or a digit).

On a new machine the directory does not exist yet. `hpc add` creates it; to write a file by hand,
create it first with `mkdir -p ~/.config/compute/clusters`.

### Keeping the registry in git

The cluster files carry your usernames, SLURM accounts and grant IDs (no credentials). One way to
keep several machines in sync is to make the directory its own private git repository and link it
into place:

```sh
git clone git@github.com:YOU/my-clusters ~/my-clusters    # your own private repository
mkdir -p ~/.config/compute
ln -s ~/my-clusters ~/.config/compute/clusters            # where no clusters directory exists yet
```

From a checkout of this repository, `./install.sh --clusters "$HOME/my-clusters"` makes the same
link; it refuses to replace a real directory. A renewed grant or a new server is then an edit and a
commit in that repository, and every machine picks it up on `git pull`. Pointing
`$COMPUTE_CONFIG_DIR` at the repository works as well.

## Adding a server: `hpc add`

One command adds a server, if it has an ssh alias that logs in without a prompt (`ssh NAME true`):

```sh
hpc add newcluster                      # or: hpc add newcluster --ssh some-alias
```

That takes one ssh round-trip to detect the scheduler, `$HOME`, the GPUs (on a workstation), and
the partitions and your SLURM accounts (on a cluster). It writes the cluster file with those filled
in, and the parts it cannot detect (`budget_probe`, a grant's `limit` and `ends`) as commented-out
lines that say what belongs there. It then runs the offline checks of `hpc doctor` on the new file,
probes the server once and prints its row of the overview. It exits 2 when the checks find a
problem or a warning, as `hpc doctor` does.

It refuses to overwrite an existing file, refuses a name that cannot be a server name, and refuses a
name another cluster file already declares (`error: PATH already declares a server named 'NAME' —
pick another name`); each of these exits 1. Without a NAME, and without `--from-skill` to take one
from, it is a usage error and exits 2. It writes
into the directory the other commands read (see above), and creates the first directory of that
list when none exists yet. If `$COMPUTE_CONFIG_DIR` names a
directory that does not exist while another one is in use, it stops and names both: create the
directory (it then becomes the only one read) or unset the variable.

The probes are bash scripts. Each ssh call sends one fixed command, `bash -c 'eval "$(cat)"'`, and
the script follows on standard input, so the server needs `bash` installed but the login shell only
has to start it. That works with bash, zsh, dash and fish as the login shell; csh and tcsh are
untested.

## Writing a file by hand

```sh
mkdir -p ~/.config/compute/clusters
hpc example slurm > ~/.config/compute/clusters/newcluster.yaml
$EDITOR ~/.config/compute/clusters/newcluster.yaml
hpc doctor
```

`hpc example --list` names the ready-made files for specific computing centers; `hpc example
meluxina` prints one. Each recipe lists, in the comment at its top, the `YOUR-...` placeholders it
contains: `YOUR-PROJECT` in every recipe, and in some `YOUR-USER`, `YOUR-DATA-DIR`,
`YOUR-START-DATE` or `YOUR-LIMIT`. Replace each one, then run `hpc doctor`: every key or value that
still holds a placeholder (a `YOUR-...` one, or a `<...>` one of the `slurm` and `box` templates)
is a hard finding, and doctor exits 2, so a recipe saved unedited does not pass. Placeholders in
comments, such as a commented-out `limit: YOUR-LIMIT`, are not counted.

Every key is optional. `ssh` defaults to the server's name and `scheduler` to `slurm`, so a
workstation needs `scheduler: none` and a cluster whose ssh alias is its name needs nothing more.
A missing key makes the display thinner and is never an error: no `budget_probe` means the budget
cell says so, no `node_overview` means no per-node table, no `allocations` means no expiry warnings.
`hpc doctor` checks the file offline and names the key at fault.

## Every key

Top-level keys:

| Key | Value | What it does |
|---|---|---|
| `name` | a server name | The server's name in every view. Defaults to the file name, and should equal it: a different name is a warning. Letters, digits, `.`, `_` and `-`, starting with a letter or a digit; another value is a warning and the file name is used. When several files declare the same name, the one named after it (else the first in alphabetical order) keeps it, and each other one is a load error, listed under its own file name. |
| `scheduler` | `slurm` (the default) or `none` | `none` makes the server a workstation: its cards and processes come from `nvidia-smi`, and its budget is the free disk in `$HOME`. Any other value is a hard finding in `hpc doctor` and is read as `slurm`. |
| `ssh` | an alias from `~/.ssh/config` | Where the probes run (`ssh ALIAS true` must work without a prompt). Defaults to the server's name. Letters, digits and `. _ @ -`, starting with a letter, a digit or `_`; another character, or another first character, makes the file a load error. A value that is not text (`ssh: 12`, `ssh: true`) is a warning, and the server's name is used. |
| `local` | `true` or `false` | `true` runs the probes in a local bash on this machine, without ssh: for the machine `hpc` runs on. A server whose name or ssh alias is this machine's host name is probed locally even without it. |
| `label` | text | A longer name, shown beside the server's name above the detail tables of `hpc watch` and in `hpc doctor --json`. |
| `accounting` | text | How the site bills time. `hpc doctor` prints it in its inventory, and `hpc budget` prints it under the table when the table shows one server. |
| `fs_root` | an absolute path | Your project directory on the server. No view reads it; `hpc doctor` lists it in its inventory. On a cluster it must not start with `~` (a hard finding), because SLURM does not expand a tilde in `#SBATCH --output`. |
| `internet` | a mapping with `login` and `compute`, each `true` or `false` | Whether the login node and the compute nodes reach the internet. `hpc doctor` prints a line for each `false` in its inventory. |
| `node_overview` | `true`, a partition name, or a list of partition names | Turns on the per-node table of a cluster (`hpc nodes`, `hpc -d`) and the GPU count in FREE CAPACITY, for those partitions; `true` means every partition. Without it FREE CAPACITY reads `n/a`. A partition name is letters, digits and `. _ + -`, starting with a letter, a digit or `_`. |
| `defaults` | a mapping | Only `defaults.partition` is read: the partition `hpc nodes NAME --all-partitions` shows for a cluster without `node_overview` (every partition when it is not set). Other keys under `defaults` belong to the job-submission skill described below and are not checked. |
| `allocations` | a mapping of grants | The grants on a cluster; see [Allocations](#allocations). |
| `budget_probe` | a shell command line | The machine-readable budget; see [the budget_probe contract](#the-one-site-specific-piece-budget_probe). |
| `budget_cmd` | a shell command line | The fallback when there is no `budget_probe`: its last line with a digit in it becomes the budget cell. |
| `budget_min_interval`, `budget_interval`, `probe_min_interval`, `probe_interval` | seconds | How often the server may be asked; see [below](#how-often-a-server-is-asked). |
| `status` | `disabled` or `access_expired` | Marks the server out of service; see [Retiring a server](#retiring-a-server). Another value is a warning and is read as unset. |
| `status_note` | text | The reason, shown in place of the data of a server marked out of service. |
| `auth_hint` | text | The remedy for a login that lapses by design; see [below](#sites-whose-login-lapses-auth_hint). |
| `ssh_multiplex` | `true` or `false` | Probes share one ssh connection; see [below](#sharing-one-ssh-connection-ssh_multiplex). |

The keys of one entry under `allocations:`:

| Key | Value | What it does |
|---|---|---|
| `account` | a SLURM account | The account the grant is billed to, and the key the budget probe's lines are joined on. Letters, digits and `. _ @ : -`; any other character, or no account at all, is a hard finding. Quote an account that is all digits: unquoted, it is read as a number and reported. |
| `units` | text | The unit the grant is metered in (`node-h`, `gpu-h`). A probe line's `unit=` takes precedence. |
| `limit` | a number | The size of the grant, in `units`. A probe line's `limit=` takes precedence. |
| `ends` | a date, `YYYY-MM-DD` | The date the grant ends: the 30-day expiry warning, the ENDS column and the alert once it has passed, with or without a budget probe (see [Allocations](#allocations) for the one exception). |
| `resets` | `monthly` | The site refills `limit` on the first of each month; see [Allocations](#allocations). |
| `current` | `true` or `false` | Marks the default account to submit with; at most one allocation may carry it. |
| `status` | `expired`, `disabled` or `access_expired` | Drops the grant from every view, whatever its `ends` says; `hpc doctor` warns that it has ended. |
| `fs_root` | an absolute path | The grant's own project directory; `hpc doctor` shows it when it differs from the server's. |
| `pool` | a server name | The grant has no limit of its own and draws on that server's grant with the same account; see [Allocations](#allocations). |

Cluster files written for the separate job-submission skill (`slurm-experiments`, see
[Importing from another registry](#importing-from-another-registry)) carry keys this tool does not
read: `transfer_node`, `cuda_module`, `cuda_home`, `module_init`, `unset_slurm_env`, `partitions`,
`partition_time_caps`, `umask`, `max_gpus_per_job`, `min_cpus_per_gpu`, `uv_bin` and
`env_build_wrapper`. They are accepted without effect, and the inventory of `hpc doctor` lists them
in one line per server: `· keys only the job-submission skill reads, ignored here: …`. The shipped
site recipes carry none of them. The names under `partitions` are still checked, because a
partition name ends up on a command line.

Any other key is a warning (most likely a typo) and is not read. A value of the wrong kind (text
where a number belongs, a quoted `"true"`, a date that does not parse), a printed text that holds a
control character, and a key written twice in one mapping are warnings too: the value is read as
unset (for a key written twice, the last one is read) and the rest of the file works. A file that
is not valid YAML, an `ssh` alias or a partition name outside the characters given above, and a
`name` another file already declares make the file a load error: `hpc doctor` reports it as a hard
finding, and the server's row in every view says the file does not load.

## Allocations

`allocations:` lists the grants on a cluster, one entry per grant:

```yaml
allocations:
  main:
    account: my-slurm-account   # allowed characters: A-Z a-z 0-9 . _ @ : -
    units: node-h
    limit: 1000
    ends: 2027-07-31
    current: true
  second:
    account: other-account
    units: node-h
    limit: 1000
```

The budget view reports every allocation listed here, one row per grant, plus a summed total.

- `ends` is the date the grant ends. Omit it while the end date is not confirmed: a guessed date either hides the 30-day expiry warning or invents an alert. The
  date is read from this file, so the grant shows it, and raises its expiry alerts, whether or not
  the cluster has a `budget_probe`. The exception is a cluster with a `budget_cmd` and no
  `budget_probe`: its budget is one row for the whole server, read from that command, with no grant
  in it, so the overview shows no ENDS date and no expiry alert for its grants. `hpc doctor` still
  warns about a grant that ends within 30 days or has ended.
- `resets: monthly` marks a quota the site refills on the first of each month (Meluxina's). `used`
  and the percentage are then this month's, and the grant can still carry its `ends`. RUNS OUT and
  the `budget_runs_out` alert fire for it only when the quota is empty before the next refill and
  before the grant ends. Any other value is reported by `hpc doctor` and read as no refill.
- `current: true` marks the default account to submit with; at most one allocation may carry it.
  It is not a budget filter. Where several grants are live and none is marked, `hpc doctor` warns
  that there is no default account.
- `units` names the unit the grant is metered in. Choose the one that runs out, and have the
  `budget_probe` print its numbers in that unit: the tool stores whatever number the probe prints
  and does not convert between units.
- `pool: <server>` instead of `limit:` means the allocation has no limit of its own and draws on
  that server's allocation with the same account, which must have a `limit`. `hpc doctor` checks
  that the server, the account and its limit exist. For instance, the three MUSICA sites (Vienna,
  Innsbruck, Linz) share one token pool: one cluster file carries the limit and the end date, and the
  other two set `pool:` to that server. A pooled row shows only its own usage (`0 gpu-h used`, then
  `<server> pool` where the remainder would be), with no percentage, no RUNS OUT and no place in a
  total. The row that carries the limit is the grant: what it shows as remaining, its percentage, its
  warning at 90 % and its RUNS OUT count the usage and the rate of every site that draws on it, and
  `(N here)` after the usage in `hpc budget` names that site's own part. Each site reports only
  itself, so the sum is made when the fleet is read (`pool_used` in the JSON; `used` stays the site's
  own reading). A site that could not be read counts as nothing until it answers.

## The one site-specific piece: `budget_probe`

Every computing center has its own quota tool (`myquota`, `billing`, `sshare`), so the budget is a
one-line shell command in the cluster file rather than code in the tool. The line runs on the
cluster exactly as written, once per cluster however many grants there are, and prints one line
per account on stdout:

```
account=<name> used=<number> [limit=<number>] [unit=<string>]   # quota-metered sites
account=<name> fairshare=<0..1>                                 # no quota, priority scheduling
account=* used=0 [unit=<string>]                                # sentinel: a listed account absent
                                                                # from the output has zero usage
```

Lines join to the file's `allocations:` by exact account match. A line's `limit=` and `unit=` take
precedence over the file's values; the file fills what the line omits. So a cluster with several
grants gets one budget row per grant plus a summed total. An account the output names and the file
does not list gets no row; it raises a warning naming the account, so a newly granted project is
noticed. (A file with no `allocations:` at all shows the probe's lines as they are, one row each.)
A listed account with no line is shown as an error, unless the probe also prints the `account=*`
sentinel, which declares that absence from the output means zero usage (for site tools that omit
rows for unused accounts). A `used=`, `limit=` or `fairshare=` value that is not a finite number
(`nan`, `inf`, or any other text) makes that grant's budget an error. If the site tool needs the
account as an argument, write it literally: the YAML names it a few lines up. The line's exit
status counts: a non-zero status fails the budget for that run, whatever the line printed, and the
last good reading stays in the table. So end the line with a command that succeeds whenever its
output is usable. Every shipped recipe ends in an
`awk` for this reason; Discoverer's also exits with status 1 when the site tool printed nothing, so
an empty reply keeps the last reading instead of replacing it. stderr is discarded. The same rule
applies to `budget_cmd`.

Running the line once per cluster matters for sites whose quota tool is rate-limited (Meluxina's
`myquota`, for instance). `budget_min_interval` (seconds, default 20) sets the shortest time before
the budget is asked again; 0 switches that floor off.

`budget_cmd` is the human-readable fallback when no `budget_probe` is written: its last line with a
digit in it becomes the budget cell, with its column padding squeezed out. That cell stands for the
whole server, so the grants of such a cluster show no end date (see [Allocations](#allocations)).
Adapting the tool to a new site means writing the `budget_probe` line, not changing the code.
`hpc example slurm` describes the contract inline, and `hpc doctor --probe` runs every probe live
and checks its output against the contract (useful after a site's maintenance, when a quota tool
may have changed).

## Retiring a server

Retire a server and keep its file (a spent grant with no renewal, access that has ended) with two
top-level lines in its cluster file:

```yaml
status: disabled
status_note: "retired — grant spent, no new compute"
```

No connection is made to it any more. Its row stays in the overview with STATUS `config` and `n/a`
cells, its alerts are replaced by one note carrying `status_note` (shown with `-d`), `hpc budget`
lists its grants with `status_note` in place of the usage, and `hpc doctor` lists it as out of
service. Its row is stored in the cache even by a run that reached no other server.
`status: access_expired` does the same for a site you currently cannot reach at all. Deleting the
two lines brings it back; for a new grant also update `allocations` and any account or date written
into `budget_probe`. A running `hpc watch` reads the
cluster files once, when it starts, so restart it after any edit to a cluster file.

## How often a server is asked

Per-server overrides of the intervals of the [probe gate](reference.md#the-probe-gate), the rule
that decides when a server may be asked again, in seconds:

```yaml
probe_min_interval: 30     # queue, nodes and cards: the floor no command gets under
probe_interval: 60         # queue, nodes and cards: a bare `hpc`, the timer, `hpc serve --refresh`
budget_min_interval: 20    # budget: the floor
budget_interval: 780       # budget: everything except `hpc budget`
```

Omit them to keep the defaults shown. A workstation defaults to 10 s for both of the first two.

## Sites whose login lapses: `auth_hint`

Some sites make logins lapse by design: a login certificate issued through two-factor
authentication that is valid for some hours, or an ssh master connection that only an interactive
login with a one-time password opens. On such a site a probe that fails on ssh's "Permission
denied" is routine, and the raw denial reads like a broken key. `auth_hint` names the remedy:

```yaml
auth_hint: "2FA lapsed — run `ssh <alias>` (OTP)"
```

The hint then leads the row's error, with the denial behind it for debugging. A site with an
`auth_hint` also gets the [auth precheck](reference.md#auth-precheck): no login is sent that this
machine's own ssh files show will fail, and `hpc doctor` notes when there is no valid login or how
long the certificate is still valid.

## Sharing one ssh connection: `ssh_multiplex`

`ssh_multiplex: true` (off by default) makes the probes of that server share one ssh connection:
`ControlMaster=auto`, a private `ControlPath` under `$XDG_RUNTIME_DIR/hpc-compute` (else `~/.ssh`)
and `ControlPersist=120`, so an `hpc watch` refresh does not log in again. A persisting master
connection is a standing session on the login node, so enable it only where the site's policy
allows that. It has no effect for a host whose `~/.ssh/config` already sets a `ControlPath`: that
master is used as it is.

## Importing from another registry

This section matters only if you also use `slurm-experiments`, the Claude Code skill of
[hpc-experiments](https://github.com/research-tooling/hpc-experiments) that submits SLURM jobs;
`hpc` works without it. That skill keeps its own cluster files, describing the same sites for
submitting jobs, in
`~/.claude/skills/hpc-experiments/skills/slurm-experiments/resources/clusters/` when installed as
that repository's README says (or `~/.claude/skills/slurm-experiments/resources/clusters/` for a
skill installed on its own). `hpc add --from-skill PATH` reads one of
those files and writes the subset this tool uses:

```sh
hpc add --from-skill PATH                    # offline; the name comes from the file
hpc add --from-skill PATH --ssh mycluster    # ... and merge in a live probe
```

It maps `default_chdir` to `fs_root` with `{account}` resolved (that directory is usually not
`$HOME`), plus the accounts, the default partition, `internet:` and the node specifications as a
comment. It does not invent a `budget_probe`: the skill parses its quota tool in bash, so the file
gets a commented-out stub that names that command and parser as a starting point. Keys only the
skill uses (billing weights, wallclock caps, QOS lists) are named in one line, `keys only the
job-submission skill reads, ignored here: …`, rather than dropped without a word. An `ssh_host`
that is a fully qualified host name or needs a non-default port gets a TODO in the file and a
warning: `ssh:` is one string and cannot carry a user, a port or a key, so it needs an
`~/.ssh/config` alias (if one already points at that host, it is used). A host or alias with a
character an `ssh:` value may not hold is not written; the server's name takes its place, with the
same TODO and warning.

If the target file already exists this becomes a drift check instead: the two cluster files are
compared field by field, only the differences are printed, nothing is written, and the exit code is
2 when they disagree and 0 when they do not. `--force` overwrites.

`hpc doctor` runs the same comparison for every server that has a cluster file of the skill and
reports each field that differs as a note (`FIELD: the skill's cluster file says …, this registry
…`). It looks in `$COMPUTE_SKILL_CLUSTERS` when that is set, and otherwise in the first of the two
locations above that exists (below `$CLAUDE_CONFIG_DIR` instead of `~/.claude` when that is set).
