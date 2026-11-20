"""Probes: the shell commands this tool runs on a server, and the pure parsers for their output.

Only ``ssh.py`` touches a subprocess. Everything else in this package is a pure function from the
text a probe printed to typed rows, which is what makes the whole layer testable from recorded
fixtures with the network guard armed.

Some details of the command strings answer a behavior of the site tools: a ``:|`` suffix on every
``sinfo -O`` field, ``COLUMNS=200`` in front of a quota tool, an ``echo @@SECTION`` between chunks.
The comment above each constant gives the reason.

They are written for bash and are handed to the account's login shell as they are; zsh runs them
the same way. A plain POSIX ``sh`` such as dash runs the queue and GPU card probes and the budget
probes of the shipped site recipes, and fails the node table, GPU process and disk probes, which
use bash's ``${var//…}`` and ``${PIPESTATUS[0]}`` expansions. fish fails the batched call as a
whole; with one command per call (``--no-batch``) it runs only the GPU card probe and those budget
probes. csh and tcsh do not accept the ``name=value`` assignments that the batch wrapper and most
probes use.
"""

#: The exit status of the first command of the pipeline that has just run. ``PIPESTATUS`` is bash's
#: name for it and zsh has ``pipestatus`` (counted from 1) instead. Reading only the bash name gives
#: zsh an empty string, which ``test … -eq 0`` takes for 0: a command that failed behind a pipe
#: would pass for one that answered.
FIRST_IN_PIPE = "${PIPESTATUS[0]:-${pipestatus[1]}}"
