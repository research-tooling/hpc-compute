# Publishing the status

Three ways to see the fleet without running `hpc` yourself: a static HTML page, a timer that keeps
it current, and `hpc serve`, which puts the cache behind a small HTTP server. The last section
covers installing `hpc` on another machine with `install.sh`.

## The snapshot page: `hpc html`

`hpc html` writes `~/.local/share/compute/status.html` (`$XDG_DATA_HOME` respected; `-o PATH`
chooses another place) plus a plain-text copy beside it, `status.txt` (the same name with `.txt`
in place of its last suffix), both replaced atomically and readable only by your account. So the
page itself may not end in `.txt`: `hpc html -o page.txt` is a usage error (exit 2) that asks for
`page.html` instead. The page is one self-contained file:
real tables, each row tinted by its severity, a dark theme, `<meta http-equiv="refresh">` every
five minutes, and no JavaScript, font, image or other external request, so it reads fine from a
`file://` URL on a laptop with no network. Job names and usernames come from remote machines and
are escaped.

The page carries what `hpc -d` prints: the alerts, most serious first, the fleet table with its AGE
column, each server's jobs, the node table of a cluster or the card table of a workstation, and the
per-grant budget table with RUNS OUT. Its header gives the time it was written, the machine, the
command that published it and how old the data is: `published by hpc html · data 3h old`. The text
file is what `NO_COLOR=1 hpc -d` prints, under the same header, laid out for 120 columns whatever
terminal runs the command. Both show only the servers that are in the cluster files now.

A run that reaches no server at all publishes the previous snapshot, with a banner saying so, rather
than a page full of errors; the cache file follows the same rule. `hpc html` goes through the
[probe gate](reference.md#the-probe-gate), the rule that decides when a server may be asked again,
like every other command, so a timer tick right after a manual `hpc` probes nothing and republishes
the cache. That page, and one written by
`hpc html --cached`, says it was rendered from the cache and how old the data is, and every row
keeps its real age.

## The timer

A user systemd timer keeps the page current by running `hpc html` every 15 minutes. The two units
are in the repository, in `contrib/systemd/`; they are not part of the installed package:

```ini
# ~/.config/systemd/user/compute-snapshot.service   Type=oneshot, ExecStart=%h/.local/bin/hpc html
# ~/.config/systemd/user/compute-snapshot.timer     OnCalendar=*:0/15, Persistent=true
```

From a checkout, `./install.sh --timer` copies them into place as user units and runs
`systemctl --user enable --now compute-snapshot.timer` on the real user manager of the account that runs it,
so the timer starts at once. By hand, from
a checkout or from the two files downloaded from the repository:

```sh
mkdir -p ~/.config/systemd/user
cp contrib/systemd/compute-snapshot.* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now compute-snapshot.timer
```

The service runs `~/.local/bin/hpc`, which is where `uv tool install` and `pipx` put the command by
default. If `command -v hpc` prints another path (for instance because `UV_TOOL_BIN_DIR` or
`XDG_BIN_HOME` is set), change `ExecStart=` in the copied service file to that path, then run
`systemctl --user daemon-reload`.

The timer adds up to 30 s of random delay, so the probes do not land on the exact quarter-hour,
where other timers cluster; that matters at a site whose quota tool is rate-limited. `hpc doctor`
warns when the last run of the service failed and notes when the timer is enabled but the cache has
not been refreshed for a day.

## Serving the cache: `hpc serve`

`hpc serve` puts the cache behind a small HTTP server: the same `~/.local/state/compute/last.json`
that `--cached` reads, over the network instead of a shell. It uses the standard library's
`http.server.ThreadingHTTPServer` and nothing else: no templating, no JavaScript, no third-party
dependency. Anything larger belongs in a separate application that reads `last.json` or
`hpc --json`. Without `--refresh` it never probes.

```
hpc serve [--bind ADDR] [--port N] [--refresh SECS]
```

The port defaults to 8787 (`--port 0` takes any free port). Every route shows only the servers that
are in the cluster files now; rows a removed server left in the cache file stay in the file and are
not served. Routes (GET and HEAD):

| Route                  | Behavior                                                               |
|-------------------------|-------------------------------------------------------------------------|
| `/`                     | the fleet page, rendered from the cache, with each row's age; `503` if there is no cache yet or it cannot be read |
| `/api/snapshot.json`    | the cache document, without the servers no longer configured; `404` if there is no cache yet, `503` if it cannot be read |
| `/healthz`              | `200` and `age_s=<seconds>`, the seconds since the most recent probe of any server (or `age_s=none` with no cache yet); `503` if the cache cannot be read |
| anything else           | `404`                                                                    |

A cache file this version cannot read (empty, cut off, another schema) gets `503` on all three
routes. Any other error while answering a request gets `500` with the body `internal error`, and
its reason is printed to stderr. A connection that sends nothing for 15 s is closed.

**Bind policy.** The default is `127.0.0.1`. The page carries real cluster usernames and job names,
so an address that resolves to the wildcard address (`0.0.0.0`, `::`, and other spellings of them
such as `0` or `0x0`) is refused with exit 1, as are an empty address and a name that does not
resolve. A loopback address (`127.0.0.0/8`, `::1`) needs nothing more; `--bind ::1` works. Any other
address is allowed with a one-line warning, since naming it is the operator's choice. The usual
case is a VPN address, so the page is reachable from your other machines on that network without
being reachable from the internet:

```sh
hpc serve --bind 100.64.1.2 --port 8787
```

**`--refresh SECS`** (default `0`, off) runs a background thread that, every `SECS` seconds, makes a
pass through the probe gate, updates the cache and rewrites the HTML page at its default place, so
the page and the cache stay current without a separate timer. Each pass is a general pass: however
small `SECS` is, a cluster is asked for its queue at most once a minute and for its budget every 13
minutes, and a value below what the gate allows is raised with a one-line note. An error in one pass
is printed to stderr and the next pass runs as usual. `Ctrl-C` stops the server and any ssh call in
flight.

Errors are always printed to stderr. A line per request is printed only with `COMPUTE_SERVE_LOG=1`
in the environment.

## Installing on another machine: `install.sh`

A machine with internet access needs only
`uv tool install git+https://github.com/research-tooling/hpc-compute`. `install.sh` is for running
from a checkout: it installs that checkout as an editable uv tool, so edits to the checkout take
effect at once, and it can set up the pieces around it in the same step. It needs `ssh` and
[uv](https://docs.astral.sh/uv/) (`--install-uv` runs uv's official installer when uv is missing),
and no sudo.

```sh
git clone https://github.com/research-tooling/hpc-compute
cd hpc-compute
./install.sh                                   # editable install, then `hpc doctor` (only if cluster files exist)
./install.sh --clusters "$HOME/my-clusters"    # ... and link your cluster files into place
./install.sh --timer                           # ... and enable the 15-minute snapshot timer
```

From a machine where `hpc` already works, one command sets up the next one: it copies the checkout
over ssh (`rsync`, needed on both machines) and runs the installer there. This is also the way onto
a machine that cannot clone from GitHub itself.

```sh
./install.sh --to otherhost --timer            # run from anywhere inside your checkout
```

By default the target gets the checkout at the same path relative to its `$HOME` as this one has
here; `--remote-dir path/under/home` overrides it. The copy removes files on the target that are no
longer in the checkout, and leaves out what `.gitignore` names, so the installer refuses a target
directory that is neither empty nor an earlier copy of this project. `--clusters DIR`, `--timer`,
`--probe` and `--install-uv` are passed on; `DIR` is then a path on the target. A target directory
or a `--clusters` path that contains a backslash is refused before anything is copied, because a
fish login shell on the target would read it differently.

The installer is safe to run again. It installs the checkout with
`uv tool install --force --editable`, which replaces an earlier installation in one step, so a
failed install leaves the earlier one in place. It links `~/.config/compute/clusters` to
`--clusters DIR` when given (`DIR` must be an absolute path, and an existing config directory is
otherwise left as it is) and installs and enables the timer with `--timer`. When there are cluster
files it then runs `hpc doctor` (and `hpc doctor --probe` with `--probe`); without any it names the
next step instead: `hpc add NAME [--ssh ALIAS]` or `hpc example slurm`. Doctor findings (exit 2; a
grant that ends within 30 days is one) are printed as a warning and do not stop the install; only a
doctor that fails to run does. It refuses to replace a real `~/.config/compute/clusters` directory
with a symlink, and warns when `~/.local/bin` is not on your `PATH`.

The installed timer units are copies of `contrib/systemd/`, so running the installer again also
brings them up to date: without `--timer` it reinstalls units that are already there and differ
from the checkout, and it never creates them, so the timer stays opt-in.

One thing stays manual, because it cannot be automated: ssh access. That means the
`~/.ssh/config` stanzas and the keys or certificates. Some sites make logins lapse by design (a
certificate issued through two-factor authentication, a connection opened with a one-time
password); give those an [`auth_hint`](configuration.md#sites-whose-login-lapses-auth_hint). When
there are cluster files, the installer lists the `ssh:` aliases that have no `Host` stanza in
`~/.ssh/config` yet (it does not follow `Include` lines); `ssh <alias> true` is the check.
