# Orchestration

How whoever runs several agents lands their work: the agents, the merge
pipeline and the queues of shared machines. The rules every agent follows,
the Windows host's exception for merges among them, are
[AGENTS.md](../AGENTS.md)'s.

## Agents and lanes

- **Keep agents few**: as many as the critical path needs, each stopped when
  its work is done.
- Lanes split by feature, never by vendor, and a check fans out one leg per
  GPU kind at once.

## The merge pipeline

- When the merge pipeline is idle and any finished lane waits, start a run
  with every finished lane at once; lanes still running form the next batch.
  Add no lane once a batch's checks start. The moment its last check passes,
  merge it into its target, or report it ready where the owner holds that
  branch's merges.
- When a batch fails, take the failing lane out and run the rest as the next
  batch; the lane rejoins once fixed.
- Log each lane's finish and merge times in the checklist file. If a finished
  lane waits more than one pipeline run for its own run to start, fix the
  pipeline before starting more lanes.
- Report progress as merged commit hashes and each finished lane's wait. A
  plan is not progress.

## Queues and polls

- Never let an agent block on a command that returns only when a queued job
  starts: submit and poll, or time out near the expected wait. Every 15
  minutes, check each agent and remote job, and act on any with no new
  output.
- On a first-in-first-out queue without backfill, submit a whole-machine job
  only when that machine has nothing running or queued; otherwise it holds
  the head of the queue while the machine drains. Submit short jobs before
  long ones.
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
- Shared test machines serve the merge pipeline first: queue measurements
  only while no pipeline job waits, since queue wait grows steeply as a
  machine nears full use. Run a harness on its shortest case before a long
  run, and stop a series at a harness fault until it is fixed.
