#!/usr/bin/env bash
set -euo pipefail

# Nightly local pipeline (rig data -> /data/data, video tables, shared export).
# DB credentials are sourced from .env inside the client container (see cron_common.sh).

source "$(dirname "$0")/docker/cron_common.sh"
vr4mice_cron_init

vr4mice_git_info
vr4mice_compose_up db client

# Optional step: a failure must not prevent the ingest of already registered mice.
vr4mice_run_sync_base || echo "WARNING: sync_base failed, continuing without it." >&2
vr4mice_run_sync_days
vr4mice_run_cron_scenario local
