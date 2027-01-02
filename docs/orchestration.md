# Orchestration

How whoever runs several agents lands their work: the agents, the merge
pipeline and the queues of shared machines. The rules every agent follows,
the Windows host's exception for merges among them, are
[AGENTS.md](../AGENTS.md)'s.

## Agents and lanes

- **Keep agents few**: as many as the critical path needs and at most 15 live
  at once, each stopped when its work is done.
- Lanes split by feature, never by vendor, and a check fans out one leg per
  GPU kind at once.

## The merge pipeline

A landing is one run of `scripts/internal/land.py BRANCH...`, whose header
says what it does and takes. `--dry-run` prints its checks and their jobs and
starts none.

- When no landing runs and any finished lane waits, start one with every
  finished lane at once; lanes still running form the next. That one need not
  wait for the end of the first: `--after TIP` stacks it on the first's frozen
  tip and starts its checks, and it pushes once the first has landed. Stop it
  where the first ends red.
- **One frozen tip.** The script rebases the lanes on origin's `development`
  and freezes that tip: no lane and no fix joins it afterwards.
- **Cheap checks first.** The lints, and the tests of the modules of reims-ctl
  that changed, run before anything long starts. One red there, or the first red
  after them, ends the landing.
- **Green lands by itself.** With `--push` the script moves origin's
  `development` and `master` to the tip as the last check passes, and the main
  checkout's `development` after them. No person's word stands between.
- When a landing fails, take the failing lane out and land the rest; the lane
  rejoins once fixed.
- Where origin moves meanwhile, the script rebases the tip and runs again
  only the checks that both sides' changes ask for.
- **Checked ahead, pushed later.** A tip that a call without `--push` found
  green is pushed with `--checked TIP`, never with a `--skip` that says so: the
  script compares TIP's tree with the one it pushes, after the last rebase, and
  runs the cheap checks again where they differ.
- **A check runs once on the same files.** `--leg LEG COMMIT` runs one check of
  a commit ahead of its landing, and a landing takes each check that was green
  on the same files with the same commands, whichever call ran it, and says
  whose log it goes by. So a check run early is run through `land.py`, never by
  a job of one's own that no landing can find.
- **After the push, GitHub's CI** runs what the landing left to it
  ([development.md](development.md), "CI"). Read its run when it ends. A red one
  is mended forward at once, before the next landing: `--push` refuses while
  master's newest ended run is red, but with `--fixes-ci`, for the mend. Once
  the mend has landed, that run stops no push, and nothing waits for the mend's
  own run: the newest tip's run covers both.
- **The Windows host's tests and `tests-at-rest` run behind the push**, and nothing
  waits for them, so a red one is easily missed. The second has the tests that make
  an rt device run one at a time from a card's lowest clock, on a machine that must
  be empty (`land.atrest` in git's configuration). A job that waits for that lets few
  others begin there, so it isn't sent, or is taken back, while a landing's check, a
  boot or any other job of ours with a card waits for that machine or runs on it, and
  its build goes to no machine that one waits for. The landing keeps a record that
  it owes each until it ends green. The next push is refused while such a run ended red, or never
  ended, and nobody said why: read it, then name it with `--behind TIP=WHY`, what
  it found and who mends it. The mend need not be in yet, so it holds nothing up.
  Each later landing prints the reason, until such a run ends green.
- **The Windows host's base build renews itself.** A run of those tests at a commit
  of development leaves its workspace as the base, held for 24 hours, so that the
  next build compiles only what changed, and any other run holds the base it
  started from for 24 hours more. A run whose build found none says `THE BUILD
  STARTED FROM NOTHING` and why in its last line, and took 15 to 45 minutes longer.
- **The disk is tidied after each push.** `land.py` runs
  `scripts/internal/tidy_disk.py`, which removes what is ours and over: cargo's
  checkouts of metal2vulkan that nothing names, our potluck workspaces whose
  hold is over, the worktrees of landings that were killed (any other removes
  its own as it ends), and landings' logs after three days. `target/land` is
  `land.py`'s alone and no lane works there: only a tree that is as `land.py`
  left it, and that no process works in, is removed, and any other worktree
  there is told as `DISK`. Its last line says how
  much is left. One that starts with `DISK` is acted on at once: find what grew
  and remove its cause. `--dry-run` lists what it would remove, and
  `git config land.scratch DIRECTORY` names the lanes' scratch directory for it
  to measure.
- **Push in batches.** On master a run ends before the next starts, and one that
  still waits is dropped for a newer. So what finishes while a landing runs
  goes out together in the next, not in a push for each lane.
- Log each lane's finish and landing times in the checklist file. If a
  finished lane waits more than one landing for its own to start, fix the
  pipeline before starting more lanes.
- Report progress as landed commit hashes and each finished lane's wait. A
  plan is not progress.

## Queues and polls

- potluck alone decides what runs when. A job says what it needs (a GPU, its
  RAM, the whole machine) and how urgent it is (`--priority`: a landing's
  legs 5, a lane's jobs 3), and nobody writes permits, tokens or bookings for
  it. Where two jobs must not meet, the dispatch says so. A lane whose
  measurement no other job of ours may start beside holds the machine for
  it, `scripts/internal/hold.py MACHINE LANE 90m`, and ends the hold
  (`--end MACHINE LANE`) as its last job ends.
- Cancel a job with `scripts/internal/cancel.py LANE JOB`, never with
  `potluck cancel`, which ends another lane's or project's as readily. It looks
  up the job's `lane=` label and refuses one that isn't LANE's. Take the id from
  potluck's own answer, the field `job` of `dispatch.sh --json` (`--sent FILE`
  reads it there): a refusal's text names the job that is in the way.
- Release a workspace with `scripts/internal/release.py WORKSPACE`, never with
  `potluck release`, which removes the build that the Windows machine's next
  ones start from as readily.
- A job that asks for no `--gpu` finds no Vulkan driver and no CUDA card, as
  `dispatch.sh` starts it, so a test in it that needs a card fails at once. A
  card that no job may touch is one value of git's `land.never-gpu`: a job with
  another card of that machine runs where the barred one cannot be opened
  (`scripts/internal/without-card.sh`).
- Never let an agent block on a command that returns only when a queued job
  starts: submit and poll, or time out near the expected wait. Every 15
  minutes, check each agent and remote job, and act on any with no new
  output.
- Keep a branch's builds on one node, in one workspace. Dispatch its first
  job with `--hold`; the next tip's goes there with `--workspace ID
  --advance`, which checks the new commit out over the kept `target/`, so
  cargo compiles only what changed, and a job at the same tip (the tests
  after their build) with `--workspace ID` alone. `--advance` takes only a
  commit that descends from the workspace's: after a rebase, start a new one,
  which kache fills from the node's store. Release a workspace when its
  branch lands. Tests that several GPUs run are built once for all of them,
  with `scripts/internal/test-archive.sh` ([development.md](development.md),
  "One build for several GPUs").
- A job that takes a whole machine (`--exclusive --hold-line`) holds back
  every job behind it there: 15 minutes at most.
- Run a harness on its shortest case before a long run, and stop a series at
  a harness fault until it is fixed.
