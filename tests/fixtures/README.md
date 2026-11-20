# Test fixtures

What the probes in `compute.probes` print, in files the tests read in place of a live server, plus
the registry and the configuration files the tests load. Probe output cannot carry a comment
header, so this file says where each fixture comes from. Every file listed here is read by at least
one test.

A fixture is either **recorded and redacted**, recorded from a real server with
`scripts/record_fixtures.py --redact`, or **written by hand** to the format the real tool prints.
The recordings come from the public SLURM sites `meluxina`, `deucalion`, `discoverer` and `vega`,
from one SLURM cluster that is not public (called `vale` here) and from two GPU workstations (called
`elm` and `oak` here).

**Redaction.** Usernames are `userN`, SLURM accounts `acctN` / `pN`, project directories `projN`,
job names `jobN`, the NFS server address `10.0.0.1`. The GPU UUIDs in `gpu/*_procs.txt` are invented
ones of the same format, written in by hand because the recorder does not rewrite them; every
process still joins to its card. The recorder prints the username-to-placeholder mapping to stderr
and does not store it. In a queue reply, which lists every user's jobs, the account, user and
job-name columns are rewritten by position, and an account is also replaced in every other recorded
file.

Four more kinds of value are replaced after redaction (`anonymize_recording` in
`scripts/record_fixtures.py`), each by a random draw that nothing keeps, so the real values cannot
be recovered from the files:

- **Job IDs.** Each job ID of a queue file becomes a random ID with the same number of digits, in
  the same order (a job submitted later keeps the higher number). An array suffix (`_7`) and an
  array specification (`_[1-10%5]`) are kept. The placeholder IDs `9000001…` of the hand-converted
  queue files are kept.
- **Times.** Every absolute date and time of one recording (the clock line the probe prints, start
  and end times, a date in a quota tool's header) moves by the same random whole number of minutes,
  between 20 and 200 days, forward or backward. Elapsed times, time limits and every difference
  between two times of the recording are unchanged. The format is kept. The files of one session (one server, in the recorder) share
  one offset, and the recording month is not in a file name.
- **Node numbers.** The number of a recorded node name moves by one random offset per name prefix,
  with the width and zero padding kept, in plain names, in both ends of every range and list entry
  of a node list (`gnx[301-304,310]`) and in reasons, so the same node has the same new name
  everywhere in a recording. Invented names (`andesite-h01`, `dgx1`, `schist`, …) and the
  placeholder `node` are kept.
- **Process IDs.** Every pid of `gpu/*_procs.txt` is replaced by a random one of the same length;
  one pid has one new value in the file, so a process holding memory on two cards is still one
  process.

Apart from the names and figures below, nothing else is changed: priorities, partitions, states,
GRES, limits, the columns, ANSI escapes, box-drawing characters and blank lines are what the
parsers parse, so reformatting a fixture would weaken the test.

**Names and figures.** The names of machines that are not public (clusters, workstations and their
nodes) are replaced by invented ones after recording, with `record_fixtures.py --rename FILE` and a
mapping kept outside the repository; public site names, their node names and a generic node name
such as `dgx1` are kept. An invented name keeps its place in sorted order and, where it can, the
width of the name it replaces, so the views keep their layout. Grant limits, grant start and end
dates and the percentages derived from them are invented figures, written in by hand.

## Recorded and redacted

| file | server | what it covers |
| --- | --- | --- |
| `queue/vale_queue_recorded.txt` | vale | 11 jobs of three users in three partitions, 7 of them the recording user's under two accounts: six running and one array throttled by its own `%5` (`JobArrayTaskLimit`, `StartTime=N/A`), the SLOT branch and a self-imposed reason. Limits from `5:00:00` to `8-08:00:00`, GRES `N/A`, `gres/gpu:0` and `gres/gpu:1`. The account names inside the partition names (`p_<account>_gres`) were replaced by hand. |
| `queue/deucalion_queue_recorded.txt` | deucalion | 357 jobs of 82 other users and none of the recording user's: a reply from which the parser must list no job. One job in state `COMPLETING`, GRES both typed (`gres/gpu:a100:1`) and untyped. |
| `queue/meluxina_queue_recorded.txt` | meluxina | The site shows a user only their own jobs, so the unfiltered call returns just two running array tasks of the recording user, with account, a 10 h limit and `gres/gpu:4`. Their end time is start + limit + 13 s, which is why the probe asks for `%e` instead of computing the end from `%S` and `%l`. |
| `queue/discoverer_queue.txt` | discoverer | 71 jobs in the one partition `common`, 2 of them the recording user's, pending with no start estimate while 3 jobs run: the SLOT branch. 68 pending jobs with two distinct priorities, so a real RANK. Other users' reasons include `(BeginTime)`, `(Dependency)`, `(QOSGrpGRESMinutes)` and one with commas and spaces; GRES from `gres/gpu:1` to `gres/gpu:8`. |
| `nodes/vale_sinfo.txt` | vale | `sinfo -O …:\|` GRES output: `gpu:h100:8(S:0-1)` beside `gpu:h200:0(IDX:N/A)`, a node with no `(S:…)` suffix, mixed and idle states, plus the `@@JOBS` occupancy join. |
| `gpu/elm_cards.txt`, `gpu/elm_procs.txt` | elm | A busy shared workstation: one card over the idle threshold and one under it, six processes of another user, and one pid holding memory on two cards, which must not count as two cards' worth of capacity. |
| `gpu/oak_cards.txt`, `gpu/oak_procs.txt` | oak | An idle workstation: 3 MiB held, no compute processes at all. |
| `disk/elm_df.txt` | elm | `df -h $HOME` on an NFS mount. The tests serve it for `oak` too: both workstations mount the same export. |
| `budget/meluxina_cmd.txt` | meluxina | `myquota` with its ANSI escapes intact: the tool colors its output even without a terminal, which is why the probe strips escapes first. Keep the escapes in this file. |
| `budget/deucalion_cmd.txt` | deucalion | `billing`'s box-drawing table (`│ ─ ┼ …`), the hardest case for the fallback that shows a tool's last numeric line. |
| `budget/vale_probe.txt` | vale | `account= fairshare=` rows instead of a quota, including an account `low` that the fixture registry does not list and that the join must ignore. |
| `budget/vega_probe.txt` | vega | The `sreport` probe's reply: a `used=` row for each of two accounts plus the `account=*` sentinel. A reply with only the sentinel while the accounts have usage would mean the `sreport` output changed shape. The two `used=` figures are invented round numbers. |

## Written by hand from a recording

| file | how |
| --- | --- |
| `queue/vale_queue.txt`, `queue/deucalion_queue.txt`, `queue/meluxina_queue.txt` | Converted by hand to the queue probe's format from recordings made with a probe of a different shape. `vale_queue.txt` has a pending array job with `StartTime=N/A` while other jobs run in its partition (the SLOT branch) and peer priorities that differ (11804 / 11552 / 0), so a real queue RANK. `deucalion_queue.txt` has 96 pending jobs in `normal-a100-40`, every one with priority 1, so the parser must report the depth only, and running-job end times across 13 partitions. `meluxina_queue.txt` is the empty queue: every section present, no rows. The goldens under `tests/golden/` are rendered from these three, so replacing one changes the goldens. |
| `budget/meluxina_probe.txt` | The `account= used= limit= unit=` format, one row per project, with the GPU node-hour numbers of `budget/meluxina_cmd.txt`. |
| `budget/deucalion_probe.txt` | The same format with the numbers of `budget/deucalion_cmd.txt`. The accounts are named `proj1acct` / `proj2acct` as in the fixture registry's `deucalion.yaml`, so the join matches; `deucalion_cmd.txt` calls them `acct1` / `acct2`. |

In the three converted queue files, the recording user's rows keep every recorded column and have
user `user1`. Placeholders, not site output: the account of the recording user's jobs (`acct1`,
`proj1acct`), their `gres/gpu:1`, the time limit of their pending jobs (copied from the running
ones), and in the other users' rows everything except state, partition, priority and end time
(IDs `9000001…`, `user9`, `acct9`, `job9`, limit `1-00:00:00`).

## One-line budget replies

`budget/altiplano_probe.txt`, `budget/musica-vie_probe.txt`, `budget/musica-inn_probe.txt` and
`budget/musica-lnz_probe.txt` hold one line each, the `account=*` sentinel alone
(`account=* used=0 unit=gpu-h`): the reply of an `sreport` probe for a grant with no usage yet.
Nothing in them is specific to a site. Each is the single sentinel line a probe prints when the
account has no usage, written by hand.

## Written by hand (marked `synth_`)

Cases the recorded servers were not in.

| file | why |
| --- | --- |
| `queue/synth_unknown_start.txt` | `StartTime=Unknown` (not `N/A`), both with a running job in the partition (→ SLOT) and without (→ NONE), plus a job blocked by `AssocMaxJobsLimit`: a job that waits forever while looking normal. |
| `nodes/synth_fqdn.txt` | `sinfo` returning FQDNs while `squeue` returns short names, and a node with `(null)` GRES. |
| `nodes/synth_untyped_gres.txt` | Untyped GPU GRES (`gpu:8`, `gpu:2`), and a node that also carries a `gpu_biz` pool, which `--gres=gpu:N` never draws from and which must not be counted. |
| `gpu/synth_mine_procs.txt` | The user's own processes, which carry an age and a command line, beside another user's, which do not; one of the user's processes is on a UUID the card inventory does not list. |
| `disk/synth_macos_df.txt` | macOS `df` column layout (extra iused/ifree/%iused columns, and a second percentage): why the parser anchors on the first bare percentage instead of counting columns. |
| `disk/synth_full_df.txt` | A 97%-full filesystem, so the `disk_high` alert has something to fire on. |

## Not probe output: `clusters/`, `skill/` and `ssh/`

`clusters/` is the fixture registry. `vale.yaml`, `meluxina.yaml`, `deucalion.yaml`, `vega.yaml`,
`altiplano.yaml`, `musica-vie.yaml`, `musica-inn.yaml`, `musica-lnz.yaml`, `elm.yaml` and `oak.yaml`
are redacted copies of real cluster files, with invented names for the machines that are not public
(`vale`, `altiplano`, `elm`, `oak`) and invented grant figures. Three are written by hand:
`sparse.yaml` (an ssh alias and nothing else, which must load with defaults), `launchonly.yaml`
(only keys this tool does not read, which must load and be listed as ignored) and `_TEMPLATE.yaml`
(an underscore-prefixed file, which the loader must skip).

`skill/*.yaml` are hand-written cluster files of the job-submission skill, for `hpc add
--from-skill`, in the shape of the registry of the optional `slurm-experiments` skill. They are
written by hand so that the suite never depends on the skill's files on the machine it runs on. Site, account and host
names are invented. Each one is a case the import has to handle:

| file | why |
| --- | --- |
| `skill/borealis.yaml` | the easy case: `ssh_host` is already an alias, one account, `default_chdir` carries `{account}`, a metered quota with a `quota_unit`, and two GPU nodes (small enough that a per-node table is worth suggesting). |
| `skill/caldera.yaml` | the awkward one: `ssh_host` is an FQDN, `default_chdir` and `partition_default` are both null, three accounts, no quota tool at all, and node entries that are named machines with no `nodes:` count. Its three node types have the hardware of `andesite-h01`, `dgx1` and `slate` in `nodes/vale_sinfo.txt`. |
| `skill/mesa.yaml` | `ssh_port: 8822`, a port an `hpc` `ssh:` string cannot carry, plus two accounts and a 200-node partition (far too big for a per-node table). |
| `skill/tundra.yaml` | the sparse one: no `internet:` block, no `display_name`, no GPU specs, `ssh_port: null`. A missing key is reported, not crashed on. |
| `skill/notacluster.yaml` | no SLURM markers at all: the import must refuse instead of writing `scheduler: slurm`. |

`ssh/config` is a hand-written `~/.ssh/config` for the alias lookup: an alias whose `HostName` is
one of the FQDNs above, a lowercase `Hostname` spelling, and the two shapes that must not be read
as an alias (a `Host *` wildcard and a `Match` block).

## Refreshing

```sh
uv run python scripts/record_fixtures.py --redact --rename PRIVATE.tsv           # every server in the registry
uv run python scripts/record_fixtures.py --redact --rename PRIVATE.tsv meluxina  # one server
```

`PRIVATE.tsv` maps each real name to its invented one, one `old<TAB>new` pair per line; keep it
outside the repository. Then read the diff. A recording is raw site output and can contain a login,
a path or a node name the automatic mapping never saw. From a budget reply the recorder learns the
accounts (the `account=` values and the first column of a site tool's table) but no other names, so
check those files by hand, and put back the invented grant figures the recording overwrote.