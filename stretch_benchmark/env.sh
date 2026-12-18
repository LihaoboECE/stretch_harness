#!/usr/bin/env bash
# Shared by the benchmark and offline tests.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"
export STRETCH_RESOURCES=${STRETCH_RESOURCES:-"$root/../stretch_harness"}
if [[ -n ${HARNESS_CONFIG:-} ]]; then
    source "$HARNESS_CONFIG"
elif [[ -f "$root/gpu.env" ]]; then
    source "$root/gpu.env"
elif [[ -f "$STRETCH_RESOURCES/gpu.env" ]]; then
    source "$STRETCH_RESOURCES/gpu.env"
fi
export STRETCH_RESOURCES STRETCH_MUJOCO_DIR VLM_REASONING_EFFORT VLM_MAX_TOKENS VLM_REQUEST_TIMEOUT_S
sim_runtime=${SIM_RUNTIME:-"$STRETCH_RESOURCES/cap-policy/imitation-in-homes/.stretch-sim-runtime"}
vlm_runtime=${VLM_RUNTIME:-"$STRETCH_RESOURCES/harness_sim/.vlm-runtime"}
export PYTHONPATH="$root:$STRETCH_RESOURCES/stretch_ai/src:$sim_runtime:$vlm_runtime:${RPENT_ROOT:-$root/../rpent}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export SAM3_DIR GEOMETRY_HZ START_PADDING_CELLS ROBOT_URDF_DIR BLENDER_BIN
export GRASPGENX_PYTHON GRASPGENX_WEIGHTS
export VLM_MODEL VLM_BASE_URL
export VLM_WRIST_MODEL VLM_WRIST_BASE_URL VLM_WRIST_API_KEY VLM_WRIST_REASONING_EFFORT
export SIM_PYTHON=${SIM_PYTHON:-${GPU_PYTHON:-python3}}
