# Docker sandboxes for the SWE task on MI355

The reference harness (NeMo Gym `swe_agents`, OpenHands CodeActAgent on R2E-Gym) starts every agent and eval
sandbox with `apptainer exec` on a per-task SIF. On the MI355 cluster Apptainer cannot start any SIF:

- the kernel denies unprivileged user namespaces (AppArmor `restrict_unprivileged_userns=1`), and Apptainer 1.5.5
  is installed without its setuid starter, so plain `exec`, `--fakeroot` and unpacked sandbox directories all fail
  with "Failed to create user namespace";
- the cluster's docker-authz plugin refuses `--privileged` and `SYS_ADMIN`, so Apptainer cannot run as root inside
  a container either.

`gym_swe_agents_docker_sandbox.patch` adds `sandbox_runtime: docker` to `swe_agents`, and `start_gym.sh` selects it
(`SWE_SANDBOX=docker`, the default here; `SWE_SANDBOX=apptainer` restores the reference path). The patch applies to
yuankaichen-amd/Gym `cursor/gym-per-episode-dirs-5653` (b20bf631: policy_base_url, process-group kill, per-episode
OpenHands folders); the applied result is yuankaichen-amd/Gym `cursor/crusoe-docker-sandbox-64e3`, checked out in
`work/gym-ref`.

## What stays the same

- Task images: the same R2E-Gym SIFs, resolved by the same lookup. `sif2docker.sh` imports a SIF's root filesystem
  (its squashfs partition, unpacked byte for byte) as a Docker image the first time a node needs it, on the node's
  NVMe (Docker's data root is `/mnt/m2m_nobackup/docker`).
- Commands: the agent and eval scripts, every bind mount (same sources, targets and read-only flags), the
  `/etc/hosts` fix, the removal of `r2e_tests`, timeouts, turn limits, concurrency and the reward parsing are
  unchanged.
- Identity: the sandbox runs as uid 0 with `HOME=/root`, as the reference does under `APPTAINER_FAKEROOT`.
- Environment: the SIF's `/.singularity.d/env/*.sh` scripts (PATH with `/testbed/.venv/bin`, `VIRTUAL_ENV`,
  `NVM_DIR`, ...) are sourced before the script, as `apptainer exec` does. Nothing from the host environment is
  passed (`--cleanenv` in the reference; Docker passes none by default).
- Network: host network (`--network host`), as Apptainer shares the host's network.

## Differences

| Reference (`apptainer exec`) | Here (`docker run`) | Effect |
|---|---|---|
| Read-only SIF plus `--writable-tmpfs` overlay | Image plus the container's writable layer on NVMe, removed with `--rm` | Same: writes are private to one episode and discarded. The writable layer is not capped at the tmpfs size. |
| `--pid` (new PID namespace with Apptainer's shim init) | Docker's own PID namespace with `--init` (tini) | Same role: zombies are reaped and the episode's processes die with it. |
| `ulimit -v <apptainer_memory_limit_mb>` (virtual memory) | `--memory <apptainer_memory_limit_mb>m` (cgroup, resident memory) | Same 32 GB number, different measure: virtual-memory-hungry tools that would fail under `ulimit -v` run; resident use above 32 GB is OOM-killed instead. |
| Files written to bind mounts belong to the server's user (fakeroot maps uid 0) | Written as real root; when the script ends, the root-owned files under the episode's own folder (`/trajectories_mount`, which holds the episode's OpenHands `.eval_sessions`, `logs` and `evaluation/oh`) are chowned back to the server's user | The server copies the owner-only (0600) completion files and deletes the episode's OpenHands folders as before. The sweep covers only that one episode's files (tens of files), never a shared folder, so it does not grow with the run. |
| Mounted repos (the OpenHands checkout) appear owned by uid 0 under fakeroot | They stay owned by the server's user; the sandbox sets `safe.directory=*` through `GIT_CONFIG_*` env | git inside the sandbox accepts them as under fakeroot (otherwise "dubious ownership" and the OpenHands commit checkout fails). |
| Container file ownership as built | All files in the imported image are owned by uid 0 (the import runs unprivileged, so original owners are not kept) | The R2E-Gym images are root-built; a file owned by another uid in a SIF would become root-owned. Setuid bits that an unprivileged `unsquashfs` cannot set are dropped. |
| Sandbox start: mount the SIF (seconds) | First use on a node adds the import (about 35 s per task image); later episodes start from the cached image. `PREWARM_IMAGES=1` (`prewarm_images.sh`) imports every task image on the Gym hosts before Gym starts | With pre-warmed images no episode imports; otherwise the first episode of each task on each node is slower, within the 1800 s agent timeout. |
| Killing the client process ends the sandbox | The docker client is killed and the container is removed by name (`docker rm -f`) | Timed-out or failed episodes leave no running containers. |

The SIF lookup, the episode flow (agent and eval containers started together, eval waiting for
`output_for_eval.jsonl`), and the scoring are untouched, so rewards are computed exactly as in the reference.

## Episode phase timings

With `episode_timing_tsv` set (`ttt397.sbatch` sets it to `TTT_DIR/episode_timing-<run>.tsv`), each episode writes
timestamps to `<episode folder>/timing/`: the server (request, container launch and exit, copy-out, folder removal,
scoring), the host-side docker command (image ready, i.e. after `sif2docker.sh`) and the sandbox itself (script
start and end, hand-back end; the eval sandbox also when `output_for_eval.jsonl` appeared). The test end is the
mtime of `report.json`. The Gym head appends one row of phase durations per episode, under a file lock;
`episode_timing_summary.py` prints median, p90 and max per phase and the container overhead share.
