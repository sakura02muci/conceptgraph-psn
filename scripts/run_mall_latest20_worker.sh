#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
run_dir=$(realpath -- "$1")
worker=$2
cd "$root"
py="$root/.venv-sim/bin/python"
port=$((37060 + worker))
endpoint=$((39500 + worker * 10))
sim_source=${CGPSN_AERIALDOJO_SOURCE:-/DATA/DATANAS1/AerialDojo/AerialDojo}
map_root=${CGPSN_MAP_ROOT:-/DATA/DATANAS1/UE_EXE/new_maps}
export PYTHONPATH="$root/src:$sim_source" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
checked=$("$py" scripts/run_mall_latest20.py check "$run_dir" --worker "$worker")
mapfile -t config <<< "$checked"
gpu=${config[0]}
provider_host=$("$py" -c 'import json; from urllib.parse import urlsplit; print(urlsplit(json.load(open("configs/model.local.json"))["base_url"]).hostname or "")')
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost,$provider_host"
export no_proxy="$NO_PROXY"
"$py" - "$run_dir" "$worker" "$gpu" "$port" "$endpoint" "$map_root" <<'PY'
import json, pathlib, socket, sys
root, worker, gpu, port, endpoint, map_root = sys.argv[1:]
for candidate in (int(port), int(endpoint), int(endpoint) + 1):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", candidate)) == 0:
            raise SystemExit(f"port already in use: {candidate}")
pathlib.Path(root, f"server_{worker}.json").write_text(json.dumps({"gpus": [int(gpu)], "server": {
    "host": "127.0.0.1", "port": int(port), "endpoint_base_port": int(endpoint),
    "root_path": map_root, "launch_wait": 25, "scene_launch_interval": 5,
    "log_dir": str(pathlib.Path(root) / "server_logs" / worker)}}))
PY
"$py" -m AerialDojo.projectairsim_plugin.ProjectAirSimSimulatorServerTool \
    --config "$run_dir/server_$worker.json" --low_graphics --low_graphics_width 320 \
    --low_graphics_height 240 --texture_pool_size_mb 256 >> "$run_dir/server_$worker.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
"$py" - "$port" "$server_pid" <<'PY'
import os, socket, sys, time
for attempt in range(60):
    os.kill(int(sys.argv[2]), 0)
    try:
        with socket.create_connection(("127.0.0.1", int(sys.argv[1])), .3):
            break
    except OSError:
        time.sleep(.5)
else:
    raise SystemExit("Simulator control server never opened the port")
PY
"$py" scripts/run_pilot_eval.py --tuned-policy --python "$py" --manifest "$run_dir/worker_$worker.json" \
    --task-file "$run_dir/tasks.json" --output-dir "$run_dir/w$worker" --server-port "$port" \
    --gpu-id "$gpu" --device "cuda:$gpu" --sim-connect-timeout 90 --reuse-existing-scenes \
    --action-budget "${config[1]}" --max-decisions "${config[2]}" --model-outage-retries 1 \
    "${config[@]:3}" >> "$run_dir/worker_$worker.log" 2>&1
