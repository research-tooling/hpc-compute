# Reference

What each command takes, how to read what `hpc` prints, how it decides when to log in, and what
`hpc doctor` checks. Cluster files and their keys are in [configuration.md](configuration.md); the
HTML page, the timer and `hpc serve` are in [publishing.md](publishing.md).

## Commands and flags

`hpc` with no command is the overview, `hpc info`. An argument that is not a command is read as a
server name, so `hpc mycluster` is the overview of one server and `hpc -d` the detailed overview of
all of them. Each command takes only the flags it acts on, and they may stand before or after it
(`hpc --json budget` is `hpc budget --json`). `hpc COMMAND -h` lists them.

| Command | Its own flags | Shared flags |
|---|---|---|
| `hpc [SERVER]` | `-d` | probing flags |
| `hpc jobs [SERVER]` | `--all` | probing flags |
| `hpc nodes [CLUSTER]` | `--all-partitions` | probing flags |
| `hpc gpus [WORKSTATION]` | | probing flags |
| `hpc budget [SERVER]` | `--account ACCOUNT` | probing flags |
| `hpc watch [SERVER]` | `--interval SECS` (default 60) | |
| `hpc doctor` | `--probe` | `--json`; with `--probe` also `--timeout`, `--no-batch` |
| `hpc html` | `-o PATH` | `--timeout`, `--cached`, `--max-age`, `--no-batch` |
| `hpc serve` | `--bind ADDR`, `--port N`, `--refresh SECS` | |
| `hpc add [NAME]` | `--ssh ALIAS`, `--from-skill PATH`, `--force` | `--timeout` |
| `hpc example [NAME]` | `--list` | |

Every command also takes `--color auto|always|never` (see [Color](#color)).

A server is asked for up to three sections: its queue of jobs, its node table (a cluster with
`node_overview:`) or its cards (a workstation), and its budget. Each command asks only for the
sections it shows; `hpc budget`, for instance, asks for the budget alone. The probing flags are:

- `--json`: print the document instead of text (see [Scripts](#scripts---json---strict-and-exit-codes)).
- `--strict`: exit 3 when a requested server is unreachable or the last attempt at a requested
  section failed.
- `--timeout SECS`: the time limit of one probe (default 25 s); all probes of one server share 40 s,
  or SECS when that is longer.
- `--cached`: show the last snapshot stored on disk, with no ssh at all.
- `--max-age SECS`: reuse anything attempted less than SECS ago (see [the probe gate](#the-probe-gate)).
- `--no-batch`: one ssh call per probe instead of one per server, for a site that rejects the
  combined command.

A number of seconds must be above 0 (`--max-age` and `--refresh` may be 0) and, for `--timeout`,
`--interval` and `--refresh`, at most a week; a port is 0 to 65535, where 0 takes any free port. A
value outside that range is a usage error.

`hpc gpus` covers workstations only and `hpc nodes` clusters only; naming a server of the other kind
is an error. `hpc nodes` without a name shows the clusters that have `node_overview:` in their
cluster file; when none has, it says so and exits 0. `hpc nodes CLUSTER` for a cluster without
`node_overview:` asks the server nothing: it says on stderr that the nodes are not listed, names
`hpc nodes CLUSTER --all-partitions`, and exits 0. Under `--json` both cases are the error
`no_node_overview` (see [Scripts](#scripts---json---strict-and-exit-codes)).
`hpc nodes CLUSTER --all-partitions` shows the per-node table of a cluster without `node_overview:`
once: its `defaults.partition`, or every partition when that is not set.

## Reading the views

Every fleet table has an **AGE** column: how old the oldest data in the row is (`now` under 30 s,
then `45s`, `12m`, `3h`, `2d`; `?` when the age is not known; `-` on a row whose server is marked out
of service in its cluster file). `!` after the age means the latest
refresh of a section failed and the row shows what was read before it. A row is never relabeled
or starred for being old. The totals line under the table counts every row whose job counts are
on screen and adds `oldest data 14m` when one of them is not current.

Alerts print above the table, most serious first, one marker per severity: `✗` critical (a grant
that has ended, a blocked job, a grant 98 % consumed, a cluster file that does not load), `⚠`
warning (unreachable, a grant that ends within 30 days or is 90 % consumed, a disk 90 % full, a
failed refresh, a budget read for only some grants, a grant that runs out before it ends at its
current rate (see [RUNS OUT](#hpc-budget-and-runs-out)), an account the site reports and the
cluster file does not list), `·` note (a server marked out of service, pending jobs with no
start estimate). Notes print only with `-d`; without it they are counted (`… and 2 notes (-d)`).

STATUS is `online`, `unreachable`, `login needed` (a login was denied, or the
[auth precheck](#auth-precheck) says it would be) or `config` (marked out of service in its cluster
file, so not asked at all).

RUN and PEND count your running and pending jobs. NEXT is the soonest start among your pending
jobs: the scheduler's estimate (`~2h00m`) where there is one, otherwise `slot~2h00m`, the time until the
first running job in that job's partition is due to end (by its time limit). A slot time says when
the partition is due to have room again, not that your job starts then.

FREE CAPACITY is the number of free GPUs on a cluster with `node_overview:` (`9 of 28 GPUs`), the
number of idle nodes on such a cluster without GPUs (`3 of 12 nodes idle`), and the free GPU memory
on a workstation (`61G of 80G`). On a cluster without `node_overview:` it reads `n/a`.

REMAINING on a cluster with several metered grants leads with what is left across all of them (the
total row of `hpc budget`) and names in parentheses what one grant has left, because a job is billed to
one account: the default submit account, the allocation marked `current: true`
(`420 node-h (default 140)`), and where none is marked the grant with the largest fraction spent
(`2.8k node-h (worst 12)`). A single grant shows its percentage (`1.3k node-h (80%)`). Grants in
different units and fairshare accounts have no total and show the default or worst one alone
(`fairshare 0.250 (default of 2)`). On a workstation it is the free disk in `$HOME`.

FREE CAPACITY and REMAINING lead with a bar of the share that is left (`███░░░░░ 9 of 28 GPUs`),
drawn for the first number in the cell. A bar is full only when everything is left (all GPUs free,
nothing spent) and empty only when nothing is. A grant's or a disk's bar is green, yellow or red as
its severity is fine, warning or critical; a fairshare bar has the color of its band (good,
reduced, low priority); a FREE CAPACITY bar has the color of its cell. A grant with a limit of 0 or
less has no bar and no percentage. A bar adds nothing the text does not say, and behind one FREE
CAPACITY leaves out the word "free". Where the table would not fit the terminal the parenthetical that
names one grant is dropped first, then the bars shrink from 8 to 5 cells, then they go. Under 100 columns the table
has no bars, no NEXT and no ENDS.

ENDS is the nearest end date among the live grants, and the column is left out when no grant has
one. The date comes from the cluster file's `ends:`, so it shows, and the expiry alerts are raised,
whether or not the server has a budget probe; the exception is a cluster with a `budget_cmd` and no
`budget_probe` (see [Allocations](configuration.md#allocations)). A server marked out of service
shows no ENDS date.

`hpc -d` adds, per server, the first 10 jobs (then `… and 8 more (hpc jobs mycluster --all)`), the
node table of a cluster with `node_overview:` or the card table of a workstation, and at the end
the table of `hpc budget`. `hpc jobs` lists the same job tables, with `--all` for every job. In a
job table, STARTS is the pending job's start estimate (`~2h00m`, or `slot~2h00m` as in NEXT), QUEUE its
rank by priority among all pending jobs of its partition (`3/12`), and TIME of a running job shows
its time limit (`1h33m/10h00m`).

## `hpc budget` and RUNS OUT

`hpc budget`, and the same table at the end of `hpc -d`, list every grant, with `●` on the default
submit account of a server with several grants. Hours are in the unit that runs out, as the cluster
file's `units` or the probe's `unit=` names it (see [allocations](configuration.md#allocations)). A
pooled allocation shows only its own usage; the row that carries the limit counts the usage of every
site that draws on the grant (`pool_used` in the JSON, `used` and `(N here)` being its own site's
part).

`hpc budget --account A` keeps only the rows billed to account A, including a grant a cluster file
declares for A that has no reading yet. For an account that no cluster file declares and no budget
row carries, it shows no table: it prints
`error: no grant with account 'A' — known accounts: …` on stderr and exits 1. Under `--json` it
exits 1 as well, with the error `unknown_account` on stdout.

A metered grant with at least a day of readings behind it gets a **RUNS OUT** cell:
`2026-11-03 (22d) at 14 node-h/d` is the day it is empty at the rate of the last 7 days. The cell is
marked `⚠` when that day is before the grant ends (or, for a grant with no end date, within 14
days; for a quota marked `resets: monthly`, before the first of next month and before the grant ends); the same condition raises a warning above the overview. In a terminal too
narrow for the table the cell loses the rate first, then the date (`22d`), and then the column
becomes a line under the table.

The readings come from `~/.local/state/compute/budget_history.jsonl`, next to the cache: one line per
reading of a metered grant, appended when a budget probe answers and never by a probe of its own. An
unchanged reading is written again only after 6 h; lines older than 180 days are dropped once the
file passes 2 MiB.

## Scripts: `--json`, `--strict` and exit codes

`hpc`, `hpc jobs`, `hpc nodes`, `hpc gpus` and `hpc budget` take `--json` and print the same
document each time, versioned by its `schema_version` field (currently 3). `-d` and `--all` change
nothing in it: it always carries every job and every detail row. `--account` filters its budgets.
`hpc doctor --json` prints its own report instead: the inventory, the findings and the exit code.
Under `--json` a command that cannot produce its document prints
`{"error": {"code": ..., "message": ...}}` on stdout and exits 1, so a consumer parsing stdout gets
JSON either way. The codes are `no_clusters` (no servers configured), `no_server_of_kind` (none of
the kind the command covers), `unknown_server`, `wrong_kind` (`hpc gpus` naming a cluster,
`hpc nodes` naming a workstation), `no_cache` and `cache_unreadable` (for `--cached`, see
[the cache](#one-round-trip-per-server-and-a-cache)), `not_cached` (none of the requested servers is
in the cache), `no_node_overview`, `unknown_account` (`hpc budget --account`) and `internal` (the
tool itself failed).

`--strict` exits 3 when a requested server is unreachable or the last attempt at a requested section
failed. A server marked out of service in its cluster file is not a failure.

| Exit code | Meaning |
|---|---|
| 0 | fine |
| 1 | an error: no servers configured, an unknown server or account, no cache or an unreadable one for `--cached`, a request that is refused (`hpc add` of a file or name that exists already or of a name that cannot be a server name, `hpc serve` with a refused `--bind`), or the tool itself failed |
| 2 | `hpc doctor` found a problem or a warning (`hpc add` uses the same codes for the file it just wrote, and for a drift check that finds differences); also a usage error on the command line, such as an unknown flag |
| 3 | `--strict` and something did not answer |
| 130 | interrupted (Ctrl-C stops the running ssh calls at once) |
| 141 | stdout was closed by its reader (`hpc doctor \| head`) |

While a pass is in flight and stderr is a terminal, one line there names the servers that have not
answered yet (`waiting: mycluster, othercluster`).

## One round-trip per server, and a cache

Everything a server owes is asked in a single ssh call: the queue, the node table and the budget for
a cluster; the cards, the processes and the disk for a workstation. That is where most of the wall
clock goes, since a connection to a remote cluster costs far more than the commands do. The queue
is one `squeue` call that lists every job on the cluster; your jobs are picked out by user name, and
rank and slot estimates come from the same reply. `--no-batch` falls back to one call per probe for
a site that rejects the combined command.

Every run then writes `~/.local/state/compute/last.json` (`$XDG_STATE_HOME` respected):

```sh
hpc --cached              # render the stored snapshot, no ssh at all, with its age
hpc --max-age 300         # reuse anything attempted less than 300 s ago, probe the rest
```

`--cached` puts one line above the view with the age of the oldest data shown
(`cached · 3h old · 5 server(s)`), plus `last asked 1s ago` when a server was asked after its
newest data was read, that is, when a refresh has failed since. With no cache file yet it prints
``no cached snapshot yet — run `hpc` once without --cached``; with one this version cannot read
(empty, cut off, a schema it does not know) it prints
``the cache file PATH cannot be read by this version; run `hpc` to write a new one``. Both exit 1,
and under `--json` they are the errors `no_cache` and `cache_unreadable`.

A scoped run merges rather than replaces: `hpc gpus` refreshes the workstations and leaves the
clusters' rows and their timestamps alone. Each section records its last attempt, last success, and
any error in `section_status`. A failed section keeps its last successful data, and an older result
from an overlapping run cannot replace a newer one. A section that no longer exists on a server (its
`node_overview:` removed, a workstation turned into a SLURM cluster) loses its data, counters and
status at the next run that stores the server. After each merge the row's alerts and severity are
derived again from the data it holds. Timestamps in the document are written in UTC with their
offset.

A run that reached no server never overwrites a cache that holds data from a run that did. A server
marked out of service is stored all the same, because its row comes from the cluster file and not
from the network.

Unreachable is a normal state, not an error: each server has its own deadline and comes back as
`reachable: false` with a reason, while the others report as usual.

## The probe gate

Login nodes must not be polled too often, so every command that probes (`hpc`, the scoped commands,
`hpc html`, `hpc serve --refresh`, `hpc watch`, `hpc doctor --probe`, the probe at the end of
`hpc add`) first asks the probe gate which sections of which server are old enough to ask again. It
counts from the last *attempt* stored in the cache (a failed login is still a login), and the claim
is recorded under the cache lock before any ssh, so two overlapping runs probe once. What is not due
is shown from the cache, with its age in the AGE column.

Two numbers per section, in seconds:

| section | floor (no command gets under it) | general interval (bare `hpc`, the timer, `serve --refresh`) |
|---|---|---|
| jobs, nodes on a cluster | 30 | 60 |
| jobs, cards on a workstation | 10 | 10 |
| budget | `budget_min_interval`, default 20 | 780 (13 min, so a 15-minute timer tick that comes a little early is not skipped) |

So a second `hpc` within the minute makes no connection to a cluster at all. What the commands and
flags change:

- `hpc budget` and `hpc doctor --probe` ask for the budget by name: the budget floor applies to
  them, not the 13 minutes.
- `--max-age N` reuses anything attempted less than N seconds ago, or less than the floor ago,
  whichever is longer. `--max-age 0` therefore means "as fresh as the floors allow", not a probe on
  every call.
- `hpc watch --interval N` asks for the queue, the nodes and the cards every N seconds, but not more
  often than the floor; a shorter interval is raised to it, with a note.
- `--cached` never probes and leaves the cache file exactly as it was.
- Naming one server (`hpc mycluster`) skips the failure backoff below for it (the person asking has
  probably just renewed its certificate), but not the floor or the interval. It also sends a login
  when the [auth precheck](#auth-precheck) says the login has lapsed (the precheck reads local files
  and can be wrong). A command over the whole fleet never does, and neither does `hpc watch`, its
  `r` key included. With `--max-age` the backoff and the precheck hold even for one named server (a
  status bar that names one server).

Per-server overrides go in the cluster file: `probe_min_interval` and `probe_interval` for the
queue, the nodes and the cards, `budget_min_interval` and `budget_interval` for the budget (see
[configuration.md](configuration.md#how-often-a-server-is-asked)).

### Failure backoff

A server whose connection attempts keep failing is left alone for longer after each one: 15, 30,
then 60 minutes after a denied login (repeated failed logins are what a login node's ban rule
counts), and 60, 120, 240, then 300 seconds after a connection that was refused or timed out. A
workstation that does not answer is not held; a denied login is held everywhere. The hold is in the
cache, so the timer, `serve` and `watch` all wait out the same one.

### Auth precheck

For a site with an [`auth_hint`](configuration.md#sites-whose-login-lapses-auth_hint), the tool first
reads this machine's own ssh files, with no network: is the ControlMaster socket there (`ssh -G`),
has the login certificate expired (`ssh-keygen -L`). If the login cannot work, no connection is
made; the row is `login needed` and carries the hint, and only naming the server on the command
line sends a login anyway. If it can, the hold left by one denied login is released at once, so
renewing a certificate needs no flag and no 15-minute wait. A hold left by any number of denied
logins is released as well when the certificate file or the master socket was written after the
last of them (its modification time): the site has not refused that one yet. Anything the precheck
cannot judge leaves the stored backoff in charge.

## Color

Color is on for a terminal and off in a pipe; `--color` overrides that, and so do the two usual
environment variables. The order is `--color` first, then `FORCE_COLOR`, then `NO_COLOR`, then
whether stdout is a terminal.

## Interactive terminal: `hpc watch`

```sh
hpc watch                          # the whole fleet
hpc watch mycluster                # one server
hpc watch --interval 120           # jobs and hardware every two minutes
```

The dashboard runs entirely in the terminal, including over ssh on a headless server. It needs an
interactive terminal with keyboard input; scripts, pipes and unattended tasks should use `hpc`,
`hpc -d`, or `hpc --json` instead. No browser or display server is required. Fleet probes use the ssh
configuration and credentials of the machine running the command.

The upper table keeps the fleet in a stable order. Selecting a server updates the lower pane, which
has Jobs, GPUs / nodes, and Budget tabs. Selection and scrolling stay in place when data refreshes.
The layout fits an 80×24 terminal and shows more detail in a larger window. It uses the terminal's
own ANSI palette and default foreground and background, so it follows the terminal's color theme.
The selected row uses reverse video, and data that has just changed is underlined in bold, which
reads on light and dark palettes alike. `NO_COLOR` still removes colors.

| Key | Action |
|---------|--------|
| Arrow keys or click | Select a server or a detail row |
| Tab | Move focus between the overview and details |
| 1 / 2 / 3 | Show Jobs / GPUs and nodes / Budget |
| r | Refresh now, including while paused |
| Space | Pause or resume automatic polling |
| q / Ctrl-C | Stop polling and return to the shell |

Cached data appears immediately. Each server updates as its probe completes, so a timeout on one
server does not hold back the others. The schedule is the [probe gate's](#the-probe-gate): jobs and
hardware refresh every 60 seconds by default and budgets every 13 minutes; an `--interval` shorter
than a server's floor is raised to the floor, with a note before the screen is taken over. A server
whose connection failed is retried after 60, 120, 240, then 300 seconds, and one whose login was
denied after 15, 30, then 60 minutes. `r` skips that delay and the schedule, not the floors: inside
a floor the row comes from the cache without a connection. Nor does `r` send a login to a server
whose auth precheck says the login has lapsed; name that server on the command line for that.
Automatic refresh pauses after 30 minutes without a key, and any key resumes it. Pausing stops new
automatic probes; probes already running may still finish, and the data shown keeps aging.
Quitting stops the probes it started without closing shared ssh master connections.

The fleet table is the terminal overview's, cell for cell, in the same wording and colors: STATUS,
AGE, RUN / PEND (in one column), NEXT, FREE CAPACITY, REMAINING and ENDS, with the same bars. Where
the terminal is too narrow the cells are shortened first, the bars go next, and NEXT and ENDS are
left out after that. A failed section keeps its last successful data; the row's AGE says how old it
is, and the note above each detail table says what went wrong. Alerts are listed above the fleet
table, one per line, most serious first with the terminal's markers; an unreachable server is listed
once. The region shows up to six lines and scrolls (click it and use the arrow keys; Tab goes back to
the table). Only changed data is highlighted, not ticking clocks; there is no event history or
background notification.

The Jobs tab shows the STATE, STARTS and QUEUE cells of `hpc jobs` for each job, or the processes on
a workstation's cards. The Budget tab lists every grant of the selected server with the RUNS OUT
cell of `hpc budget`, and a `Σ active grants` row where several grants share a unit: each job still
bills one account. Fairshare and disk usage remain separate kinds of information. `hpc -d` includes
the memory and utilization of each GPU on a workstation.

## What `hpc doctor` checks

`hpc doctor` checks the cluster files and this machine's setup, offline, through the local
`systemctl`, `ssh -G` and `ssh-keygen -L`. The machine is checked as well because a snapshot timer
can fail every 15 minutes for weeks with nothing to report it.

- hard findings: no config directory, or one with no cluster files; a file that does not load (YAML
  that does not parse, an `ssh` alias or a partition name outside its characters, a `name:` that
  another file keeps); a key or value that still holds a placeholder of a site recipe or a template
  (`YOUR-PROJECT`, `<slurm-account>`), one finding each, comments not counted; an unknown scheduler;
  an `fs_root` that starts with `~` on a SLURM cluster; an allocation with no account or one with
  characters a SLURM account cannot have; more than one allocation marked `current: true`; a
  `budget_probe` that still contains `{account}`; a `pool:` that sets a `limit:` too, or names a
  server, an account or a limit that does not exist;
- warnings: an unknown key, a key written twice, a value that does not parse (an `ssh:` that is not
  text, for instance, after which the server's name is used) or a `status:` that is not a known
  value; a `name:` that differs from the file name, or that cannot be a server name (the file name is
  used); a file that is not read (ending in `.yml`, `.YAML` or another spelling than `.yaml`, or
  named so that it cannot be a server name; a name starting with `_` is skipped without a word); a
  grant that has ended or ends within 30 days; several live grants and none marked `current: true`;
  every grant ended; an allocation whose account is missing from a `budget_probe` that lists its
  accounts literally;
  `compute-snapshot.timer` is enabled and the last run of its service failed; the installed timer
  units differ from `contrib/systemd/` (checked only when `hpc` runs from a checkout);
- notes: a metered grant with no `ends` date; a server marked out of service; a timer is enabled but
  the newest successful probe in the cache is more than 24 h old; a site with an `auth_hint` has no
  login from this machine, or how long its certificate is still valid; a field on which the cluster
  file of the [job-submission skill](configuration.md#importing-from-another-registry) and this
  cluster file disagree, or a file of that skill that cannot be read.

So a site recipe saved unedited does not pass: each placeholder left in it is a hard finding, and
`hpc doctor` exits 2.

It also prints the inventory: every server with its kind (`slurm` or `workstation`), its grants and
their end dates, and where the login or compute nodes have no internet access (from the cluster
file's `internet:` key). A cluster file written for the job-submission skill gets one more line,
`· keys only the job-submission skill reads, ignored here: …`; a misspelt key is not on it, only
among the warnings. It exits 0 when there is nothing or only notes, 2 when there is a hard finding
or a warning, and 1 if the tool itself failed.

`hpc doctor --probe` additionally runs every configured budget probe live and grades each server,
and each grant on a server with several: `ok` when the output has the `account=... used=...` form
(a pooled grant too, with its own usage and its pool), `raw` for a server with only a `budget_cmd`,
which has no form to check, `BROKEN` when the output no longer parses, and `unreachable` when the
server could not be reached. A server marked
out of service gets a row `not probed`, and a cluster with neither `budget_probe` nor `budget_cmd`
a row `none`; neither is asked anything, and neither is a failure. A broken probe or an unreachable
server makes it exit 2. Under `--json` the grades are in the document's `probe` list, and its
`exit_code` is the exit status of the process, the probe's result included. It goes through the
probe gate at the budget floor, so a second run within `budget_min_interval` grades what the first
one stored.
