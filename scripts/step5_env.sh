#!/bin/bash
# =============================================================================
# Shared defaults for the Step5 910B2C reproduction scripts (source, don't run)
# =============================================================================
# Every value can be overridden from the environment.  The defaults assume the
# layout used in our lab:
#
#   <workdir>/vllm-ascend      this repo (editable install)
#   <workdir>/vllm             vllm (editable install)
#   <workdir>/venv             python env (triton-ascend 3.2.2)
#   <workdir>/.pp_partition    PP layer partition file (created by the scripts)
#
# The model / CANN paths are machine specific; set STEP5_MODEL and
# STEP5_VENDOR (or STEP5_ASCEND_HOME) on a different machine.

STEP5_REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

STEP5_VENV=${STEP5_VENV:-$(dirname "$STEP5_REPO_ROOT")/venv}
STEP5_MODEL=${STEP5_MODEL:-/mnt/hw910test-jfs/models/step5-preview-b-int8}
STEP5_HF_CONFIG=${STEP5_HF_CONFIG:-$STEP5_REPO_ROOT/scripts/start/hf-config}
STEP5_SERVED_NAME=${STEP5_SERVED_NAME:-step5-preview-b}

STEP5_LOG_DIR=${STEP5_LOG_DIR:-$STEP5_REPO_ROOT/logs}
STEP5_OUT_DIR=${STEP5_OUT_DIR:-$STEP5_REPO_ROOT/benchmark_result_pd}

STEP5_ASCEND_HOME=${STEP5_ASCEND_HOME:-/usr/local/Ascend/cann-9.1.0}
STEP5_VENDOR=${STEP5_VENDOR:-$STEP5_ASCEND_HOME/opp/vendors/step5_910B_transformer}

STEP5_BENCH_PORT=${STEP5_BENCH_PORT:-8000}

mkdir -p "$STEP5_LOG_DIR" "$STEP5_OUT_DIR"
