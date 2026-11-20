# Security notes

`hpc` reads the state of servers you already log into. This page says what it runs, where it runs
it, what it writes, and how to report a vulnerability.

## What `hpc` runs, and where

- **On a server, over ssh.** One non-interactive `ssh` call per server and pass (`BatchMode=yes`: it
  never asks for a password or a one-time code, and never stores a credential). The queries of
  `hpc` itself are read-only: the scheduler's queue and node listings (`squeue`, `sinfo`), GPU cards
  and processes (`nvidia-smi`) and the free disk. They never submit, cancel or change a job or a
  file on a server. The budget command of the cluster file also runs in that call and runs as
  written (next bullet). The script is sent to a `bash` on the server through ssh's standard input,
  so it does not appear in any command line there. Login succeeds or fails exactly as
  `ssh ALIAS true` does with your `~/.ssh/config`.
- **Cluster files are code.** The `budget_probe` and `budget_cmd` of a cluster file are shell command
  lines, and they run as written: on the server over ssh, or in a local bash on this machine for a
  file with `local: true` (and for the server whose name is this machine's host name). Their output
  is parsed afterward, but the command itself is not checked. Use only cluster files you wrote
  yourself or that come from a source you trust, and the same holds for a shared directory of them
  (`install.sh --clusters DIR` links a directory in as your config directory). The `ssh:` value is
  limited to letters, digits and `. _ @ -` and must start with a letter, a digit or `_`, so an alias
  cannot be read as an ssh option. `hpc example NAME` prints a shipped recipe for you to read before you save it.
- **On this machine.** `hpc add` and `hpc example` write nothing except what you redirect or what
  `hpc add` creates (its cluster file); `install.sh --timer` copies two systemd user units and
  enables a user timer that runs `hpc html` every 15 minutes.

## What `hpc` writes

- the cluster file `hpc add` creates, in the config directory (`~/.config/compute/clusters/`, or
  `$COMPUTE_CONFIG_DIR`);
- the cache `~/.local/state/compute/last.json`, the budget readings
  `~/.local/state/compute/budget_history.jsonl`
  (`$XDG_STATE_HOME` is respected);
- the page and text copy that `hpc html` writes, by default under `~/.local/share/compute/`
  (`$XDG_DATA_HOME` is respected, or `-o PATH`).

The cache and the page hold your job names and the account names of everyone with a running job or
GPU process on your servers. Treat them like the output of `squeue` on the cluster.
Job names are shown as written, except that control characters are removed and a line break becomes
a space. Each call's rows end in a random token that never appears in a command line on the server,
so another user's job name cannot add, change or hide rows.

## `hpc serve`

`hpc serve` serves the cache and the page over HTTP, read only. It binds to `127.0.0.1` by default
and refuses a wildcard address. It answers only requests whose `Host` header is the bind address,
`localhost` or `127.0.0.1`, which stops a web page on another site from reading it through a DNS
name that points at your machine, and it sends `X-Content-Type-Options: nosniff` and a
`Content-Security-Policy` that allows inline styles only. There is no login: anyone who can reach
the address you bind can read the page. Bind a non-loopback address (a VPN address, say) only on a
network you trust.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private vulnerability
reporting on this repository (the Security tab, then "Report a vulnerability"). Include the version
(`hpc --version`), what you did and what happened. Reports of anything else go to the issue tracker.
