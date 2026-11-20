# Reading the numbers

## Wait columns (`hpc jobs`)

All wait figures are estimates.

- `~2h51m`: SLURM's own backfill estimate for the job, on the cluster's clock. It moves as others
  submit and cancel.
- `slot~47m`: not about the job. Where a site answers `StartTime=Unknown` even to
  `squeue --start`, this is when the partition's first occupied slot is due to free (the earliest
  end among its running jobs). It is wrong in both directions: jobs exit early, and priority
  decides who takes the slot. Never present it as a job's start time; `QUEUE` gives the depth.
- `?`: no estimate: SLURM gives none and nothing is running in the partition whose end would free
  a slot. On a healthy queue, "can't tell yet".
- `QUEUE`: the job's priority rank among pending jobs in the same partition (derived; SLURM has no
  queue-position field). `3/57` = 2 ahead out of 57. `?/28` = the site gives every pending job the
  same priority, so only the depth is known and backfill decides.

A job pending with `Reason=AssocMaxJobsLimit` raises the `✗ … blocked` alert ("will wait forever")
whatever its wait cell shows, because an expired grant presents the same way. Check the account's
running jobs before repeating it: while one of the user's jobs runs on that account it is the
concurrent-jobs cap, and the job starts when one of them ends. If none of theirs runs there and
the reason persists, the allocation is dead and the job does wait forever.

## Budget cells

A server with several grants shows one row per grant in `hpc budget`, with `●` on the default
submit account. Metered grants that share a unit add a `total` row: Σused/Σlimit, the % recomputed
from the sums, never averaged. The overview's REMAINING cell on such a server leads with that total
remaining and names one grant's remaining in parentheses: `300 node-h (default 100)` is 300 node-h
over all live grants, 100 of them on the default submit account (`worst N` = the grant with the
smallest fraction left, where no default is set). Fairshare accounts and grants in different units
have no total and show one of them alone: `fairshare 0.250 (default of 2)`, `12 node-h (1%; worst
of 3)`. A narrow terminal drops the parenthetical, so a bare figure on a multi-grant server is the total
where the grants share a unit and one grant of several where they do not: `hpc budget` shows
which. Each job bills exactly one account, so a submission is gated by the submit account's
remaining, never the total. RUNS OUT is the date a grant is empty at its burn rate over the last 7
days, a projection that needs readings at least a day apart.

Units differ per server (GPU-h, node-h, tokens): the tool shows the unit the budget probe's
`unit=` names, else the cluster file's `units:`, and never converts. A node-h is a different number of GPU-h on each site, and a
fairshare factor or a disk figure is never compute hours. `hpc doctor` (offline) and `hpc budget SERVER`
print a cluster file's `accounting:` rule; read it before explaining how a cell was billed or
converting a unit, and where the file has none, say the billing rule is not recorded instead of
converting.

A grant with `pool: <server>` draws on that server's limit: its row shows `<server> pool` in
REMAINING and only its own usage. The row that carries the limit is the grant: its remainder,
percentage, RUNS OUT and alerts count every member's usage, and `(N here)` names its own part
(`pool_used` in the JSON holds the others'; `used` stays the server's own).

A grant with no `ends:` in its cluster file raises no expiry warning (`hpc doctor` lists it as a
note): check the grant's portal. A cluster with a `budget_cmd` and no `budget_probe` shows no ENDS
date and no expiry alert in the overview even with `ends:` set; `hpc doctor` still warns.

Alerts worth acting on: `budget_runs_out` (for a quota that refills monthly, the projection lands
before the next refill and before the grant ends; otherwise before the grant ends or, with no end
date, within 14 days), `unlisted_account` (the cluster reports an account the cluster file
does not list, usually a new grant), `budget_partial` (one account's row could not be read and
shows its last reading).
