#!/usr/bin/env bash
set +x
set -euo pipefail

caller_dir=$PWD
entry=$(realpath -- "${BASH_SOURCE[0]}")
repo=$(dirname -- "$(dirname -- "$entry")")
cd -- "$repo"
default_model=hfl/Qwen2.5-VL-3B-Instruct-GPTQ-Int4

usage() {
    cat <<'HELP'
Usage: bash server/run.sh COMMAND [OPTIONS]

  setup service                         Install the API and vLLM environments
  setup data [--check] [--images-only]    Download or check FashionIQ files
  setup qwen-bench                      Install the Qwen benchmark environment
  serve [start|foreground] [--model ID] Start the AI service (3b-gptq, 7b-gptq, or model ID)
  serve status                          Show service and ngrok status
  serve stop                            Stop the managed service and ngrok
  validate                              Measure Recall for Dress, Shirt, Toptee
  validate CATEGORY [--check-only]      Validate selected categories (see validate --help)
  benchmark-pipeline                    Measure full pipeline latency and VRAM
  benchmark-qwen                        Compare eight Qwen configurations
  benchmark-qwen --evaluate             Include multi-query VRAM and judge inputs
  benchmark-qwen --scores RUN SCORES    Aggregate saved judge scores
HELP
}

init_runtime() {
umask 077
runtime="/tmp/mcot-runpod-$UID"
mkdir -m 700 -p -- "$runtime"
[[ -O $runtime && ! -L $runtime ]] || exit 1
}

runpod_env() {
    export MCOT_DATA_DIR="${MCOT_DATA_DIR:-/workspace/mcot-data}"
    export MCOT_RESULTS_DIR="${MCOT_RESULTS_DIR:-/workspace/mcot-results}"
    export XDG_CACHE_HOME="${MCOT_XDG_CACHE_HOME:-/workspace/mcot-cache}"
    if [[ ${1:-} == qwen ]]; then
        export HF_HOME="${HF_HOME:-${MCOT_HF_HOME:-/workspace/huggingface}}"
        export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/workspace/uv-python}"
        export PYTHONPATH="" PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
    else
        export HF_HOME="${MCOT_HF_HOME:-/workspace/huggingface}"
        export HF_HUB_ENABLE_HF_TRANSFER=0 TORCH_HOME="$XDG_CACHE_HOME/torch"
    fi
}

new_run_dir() {
    mkdir -p -- "$MCOT_RESULTS_DIR" || return 1
    mktemp -d "$MCOT_RESULTS_DIR/$1-$(date -u +%Y%m%d-%H%M%S)-XXXXXX"
}

run_info() {
    date -u --iso-8601=seconds
    git rev-parse HEAD
    git status --short
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
}

# Keep fd 8 open in the caller for the entire job. Never invoke this in a pipe.
lock_gpu() {
    exec 8>"$runtime/gpu.lock" || return 1
    flock -n 8
}

service_env_ready() {
    [[ -x .venvs/backend/bin/python && -x .venvs/vllm/bin/python ]]
}

make_env() {
    local python_version="${2:-3.10}"
    local interpreter="python$python_version"
    local env_dir="$PWD/.venvs/$1"
    if [[ "$1" == qwen-bench && -n ${MCOT_QWEN_ENV_DIR:-} ]]; then
        env_dir="$MCOT_QWEN_ENV_DIR"
    fi
    py="$env_dir/bin/python"
    if [[ ! -x "$py" ]]; then
        if command -v "$interpreter" >/dev/null && "$interpreter" -c 'import ensurepip' >/dev/null 2>&1; then
            "$interpreter" -m venv "$env_dir"
        elif command -v uv >/dev/null; then
            uv venv --python "$python_version" --seed "$env_dir"
        else
            echo "Install Python $python_version with venv support, or install uv to provision it." >&2
            exit 1
        fi
    fi
    "$py" -m pip install "pip==24.3.1" "setuptools<81" wheel
}
process_start() {
    local stat
    local -a fields
    [[ $1 =~ ^[1-9][0-9]*$ ]] || return 1
    stat=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
    read -ra fields <<< "${stat##*) }"
    [[ ${fields[0]} != Z ]] || return 1
    printf '%s\n' "${fields[19]}"
}

managed() {
    local saved_start current_start
    read -r pid saved_start log 2>/dev/null < "$runtime/$1.pid" || return 1
    current_start=$(process_start "$pid") && [[ $current_start == "$saved_start" ]]
}

stop_managed() {
    local name=$1
    if managed "$name"; then
        kill -TERM "$pid" 2>/dev/null || true
        for ((i=0; i<30; i++)); do
            managed "$name" || break
            sleep 1
        done
        if managed "$name"; then
            printf '%s PID %s: chưa dừng. Log %s\n' "$name" "$pid" "$log" >&2
            return 1
        fi
    fi
    rm -f -- "$runtime/$name.pid"
    printf '%s: đã dừng\n' "$name"
}

launch() {
    local name=$1 output=$2 child start_time
    shift 2
    nohup setsid "$@" >> "$output" 2>&1 < /dev/null 9>&- &
    child=$!
    start_time=$(process_start "$child") || { check "$name: tiến trình đã thoát. $output"; return 1; }
    printf '%s %s %s\n' "$child" "$start_time" "$output" > "$runtime/$name.pid"
}

wait_local() {
    local deadline=$((SECONDS + ${MCOT_SERVICE_READY_TIMEOUT:-2400}))
    while managed service && (( SECONDS < deadline )); do
        # run.sh starts this FastAPI instance only after vLLM responds on port 8001.
        if grep -Fq 'Application startup complete.' "$log" &&
           curl -qfsS --noproxy '*' --max-time 3 "$local_url/openapi.json" 2>/dev/null |
            python3 -c 'import json, sys
try:
    ready = json.load(sys.stdin).get("info", {}).get("title") == "MCoT Search API"
except ValueError:
    ready = False
sys.exit(0 if ready else 1)'; then
            check "Qwen 8001: ok"
            check "FastAPI 8000: ok"
            return 0
        fi
        sleep 2
    done
    check "Qwen/FastAPI: tiến trình đã thoát hoặc hết thời gian chờ."
    check "Nội bộ token/API đơn/API batch: chờ FastAPI."
    return 1
}

smoke() {
    .venvs/backend/bin/python - "$1" "$2" >> "$checks" 2>&1 <<'PY'
import json
import os
from pathlib import Path
import sys

import requests

label, base = sys.argv[1:]
images = Path(os.environ["MCOT_DATA_DIR"]) / "fashion-iq-images"
category = os.environ["MCOT_CATEGORY"]
captions = Path("data/fiq/fashionIQ_dataset/captions") / f"cap.{category}.val.json"
probes = [
    (f"{row['candidate']}.png", ". ".join(text.strip().rstrip(".") for text in row["captions"]) + ".")
    for row in json.loads(captions.read_text(encoding="utf-8"))[:2]
]
session = requests.Session()
session.trust_env = False
session.headers["ngrok-skip-browser-warning"] = "true"

def post(stage, path, **kwargs):
    try:
        response = session.post(base + path, timeout=(10, 180), allow_redirects=False, **kwargs)
        if response.status_code != 200:
            print(f"{label} {stage}: HTTP {response.status_code}")
            return None
        return response.json()
    except (requests.RequestException, ValueError, OSError) as error:
        print(f"{label} {stage}: {type(error).__name__}")
        return None

def valid(row, text):
    return (isinstance(row, dict) and row.get("query_text") == text
            and isinstance(row.get("results"), list) and len(row["results"]) == 5
            and all(isinstance(hit, dict) and hit.get("image_id") for hit in row["results"]))

token = post("token", "/api/token", headers={"X-API-KEY": os.environ["MCOT_SEARCH_API_KEY"]})
if not isinstance(token, dict) or not token.get("access_token"):
    print(f"{label} token: thất bại")
    print(f"{label} API đơn và batch: chờ token hợp lệ")
    sys.exit(1)
print(f"{label} token: ok")
session.headers["Authorization"] = "Bearer " + token["access_token"]
try:
    files = [(name, (images / name).read_bytes(), text) for name, text in probes]
except OSError:
    print(f"{label} API đơn và batch: thiếu ảnh kiểm thử FashionIQ")
    sys.exit(1)
name, content, text = files[0]
single = post("API đơn", "/api/list", data={"text": text, "top_k": 5},
              files={"image": (name, content, "image/png")})
single_ok = valid(single, text)
print(f"{label} API đơn: {'ok' if single_ok else 'thất bại'}")
batch = post("API batch", "/api/list/batch",
             data=[("texts", text) for _, _, text in files] + [("batch_size", 2), ("top_k", 5)],
             files=[("images", (name, content, "image/png")) for name, content, _ in files])
batch_ok = (isinstance(batch, dict) and batch.get("batch_size") == 2
            and isinstance(batch.get("results"), list) and len(batch["results"]) == 2
            and all(valid(row, probe[1]) for row, probe in zip(batch["results"], probes)))
print(f"{label} API batch: {'ok' if batch_ok else 'thất bại'}")
sys.exit(0 if single_ok and batch_ok else 1)
PY
}


setup_command() {
    export PYTHONNOUSERSITE=1 PYTHONPATH=""
    case "${1:-service}" in
    data)
        shift
        case "${1:-}" in
            regions) exec python3 server/setup_data.py "$@" ;;
            gallery) exec .venvs/vllm/bin/python server/setup_data.py "$@" ;;
        esac
        for option in "$@"; do
            if [[ "$option" == --check || "$option" == --help || "$option" == -h ]]; then
                exec python3 server/setup_data.py "$@"
            fi
        done
        data_python="$PWD/.venvs/data-kagglehub/bin/python"
        if [[ ! -x "$data_python" ]] || ! "$data_python" -c 'import kagglehub' >/dev/null 2>&1; then
            make_env data-kagglehub 3.11
            "$data_python" -m pip install kagglehub==1.0.3
        fi
        exec "$data_python" -u server/setup_data.py "$@"
        ;;
    service)
        make_env backend
        "$py" -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
        "$py" -m pip install -r requirements.txt "numpy<2" transformers==4.49.0 timm==0.9.16 fairscale==0.4.13 \
            pycocotools sentencepiece "fastapi==0.115.14" uvicorn pyjwt python-multipart openai==1.93.0 \
            nvidia-ml-py "git+https://github.com/xinyu1205/recognize-anything.git"
        "$py" -m pip check
        PYTHONPATH="$PWD/segment:$PWD/src" "$py" -c 'import get_masks, model, jwt, openai, torch; print(torch.ones(1, device="cuda"))'
        make_env vllm
        index=https://download.pytorch.org/whl/cu126
        "$py" -m pip install --only-binary=:all: --no-deps --index-url "$index" xformers==0.0.30
        "$py" -m pip install --extra-index-url "$index" \
            'https://github.com/vllm-project/vllm/releases/download/v0.9.2/vllm-0.9.2%2Bcu126-cp38-abi3-manylinux1_x86_64.whl#sha256=d47bda5d71e03d975db5e0939fdb639dc8b9cd3e458ad4ab1f72b65ef630140d' \
            torch==2.7.0+cu126 torchvision==0.22.0+cu126 torchaudio==2.7.0+cu126 transformers==4.53.3 'fastapi[standard]==0.115.14'
        ;;
    qwen-bench)
        make_env qwen-bench
        "$py" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
            'https://github.com/vllm-project/vllm/releases/download/v0.10.2/vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl#sha256=e0cba6110483d9bf25c4402d8655cf78d366dd13e4155210980cc3480ed98b7b' \
            torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 \
            xformers==0.0.32.post1 transformers==4.55.2 bitsandbytes==0.46.1 nvidia-ml-py
        ;;
    *) echo "Usage: bash server/run.sh setup {service|qwen-bench|data [--check]}" >&2; exit 2 ;;
    esac
    "$py" -m pip check
    "$py" -c 'import vllm, torch; print(vllm.__version__, torch.__version__, torch.ones(1, device="cuda"))'
}

serve_command() {
    init_runtime
    local repo=$PWD local_url=http://127.0.0.1:8000
    local action="${1:-start}" selected_model=""
    if (( $# )); then shift; fi
    case "$action" in
        start|foreground)
            if (( $# )); then
                [[ $# == 2 && $1 == --model && -n $2 && $2 != -* ]] || { usage >&2; return 2; }
                selected_model=$2
            fi
            ;;
        stop|status) (( $# == 0 )) || { usage >&2; return 2; } ;;
        *) usage >&2; return 2 ;;
    esac
    case "$selected_model" in
        3b-gptq) selected_model=$default_model ;;
        7b-gptq) selected_model=hfl/Qwen2.5-VL-7B-Instruct-GPTQ-Int4 ;;
    esac
    if [[ $action == foreground ]]; then
        export MCOT_MODEL_NAME="${selected_model:-${MCOT_MODEL_NAME:-$default_model}}"
        launch_runtime serve
        return
    fi
    repo=$PWD
    exec 9>"$runtime/section-3.lock"
    flock -x 9

    case "$action" in
        stop)
            status=0
            stop_managed ngrok || status=1
            stop_managed service || status=1
            rm -f -- "$runtime/https-verified"
            if ! managed service; then rm -f -- "$runtime/service.model"; fi
            exit "$status"
            ;;
        status)
            for name in service ngrok; do
                if managed "$name"; then
                    printf '%s PID %s | %s\n' "$name" "$pid" "$log"
                    if [[ $name == service && -r $runtime/service.model ]]; then
                        read -r model_pid model_name < "$runtime/service.model"
                        if [[ $model_pid == "$pid" ]]; then printf 'Model %s\n' "$model_name"; fi
                    fi
                    if [[ $name == ngrok && -r $runtime/https-verified ]]; then
                        read -r verified_pid url < "$runtime/https-verified"
                        [[ $verified_pid != "$pid" ]] || printf '%s\n' "$url"
                    fi
                else
                    printf '%s: đã dừng\n' "$name"
                fi
            done
            exit 0
            ;;
        start) ;;
    esac

    config=${MCOT_ENV_FILE:-/workspace/.mcot-env}
    if [[ -e $config || -n ${MCOT_ENV_FILE:-} ]]; then
        config=$(realpath -e -- "$config")
        case "$config" in
            "$repo"|"$repo"/*) printf 'MCOT_ENV_FILE phải nằm ngoài repo.\n' >&2; exit 2 ;;
        esac
        set -a
        source "$config"
        set +a
    fi

    export MCOT_MODEL_NAME="${selected_model:-${MCOT_MODEL_NAME:-$default_model}}"
    if managed service && [[ $(cat "$runtime/service.model" 2>/dev/null || true) != "$pid $MCOT_MODEL_NAME" ]]; then
        printf 'Service đang chạy với model khác hoặc chưa ghi model. Chạy bash server/run.sh serve stop rồi start --model MODEL.\n' >&2
        return 1
    fi

    export PATH="/workspace/.local/bin:$PATH"
    runpod_env
    export MCOT_CATEGORY="${MCOT_CATEGORY:-toptee}" MCOT_BIND_HOST=127.0.0.1 MCOT_BENCHMARK=0
    unset MCOT_VLLM_BASE_URL
    export MCOT_VLLM_API_KEY=EMPTY
    export NGROK_AUTHTOKEN
    unset MCOT_CIR_CHECKPOINT MCOT_GALLERY_PATH

    run_dir=$(new_run_dir section-3)
    checks="$run_dir/checks.log"
    check() { printf '%s\n' "$*" >> "$checks"; }
    printf 'Log kiểm tra %s\n' "$checks"

    missing=()
    [[ -n ${NGROK_DOMAIN:-} ]] || missing+=(NGROK_DOMAIN)
    [[ -n ${NGROK_AUTHTOKEN:-} ]] || missing+=(NGROK_AUTHTOKEN)
    if (( ${#missing[@]} )); then
        check "ngrok / HTTPS: chờ cấu hình ${missing[*]}."
        printf 'HTTPS chờ cấu hình %s\n' "${missing[*]}"
    fi


    bash "$entry" setup data --check >> "$checks" 2>&1 || {
        check "Nội bộ token/API đơn/API batch: chặn bởi dữ liệu."
        printf 'Kiểm tra dữ liệu thất bại.\n' >&2
        exit 1
    }
    service_env_ready || { check "Thiếu môi trường backend hoặc vLLM. Chạy server/run.sh setup service."; exit 1; }

    if [[ -z ${MCOT_SEARCH_API_KEY:-} || -z ${MCOT_SEARCH_JWT_SECRET:-} ]]; then
        keys=/workspace/.mcot-keys
        if [[ ! -e $keys ]]; then
            key_tmp=$(mktemp /workspace/.mcot-keys.XXXXXX)
            printf 'export MCOT_SEARCH_API_KEY=%s\nexport MCOT_SEARCH_JWT_SECRET=%s\n' \
                "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > "$key_tmp"
            if ! ln -- "$key_tmp" "$keys" 2>/dev/null && [[ ! -f $keys ]]; then
                rm -f -- "$key_tmp"
                check "Không thể lưu MCOT_SEARCH_API_KEY và MCOT_SEARCH_JWT_SECRET tại $keys."
                exit 1
            fi
            rm -f -- "$key_tmp"
        fi
        supplied_key=${MCOT_SEARCH_API_KEY:-}
        supplied_secret=${MCOT_SEARCH_JWT_SECRET:-}
        source "$keys"
        export MCOT_SEARCH_API_KEY="${supplied_key:-${MCOT_SEARCH_API_KEY:?}}"
        export MCOT_SEARCH_JWT_SECRET="${supplied_secret:-${MCOT_SEARCH_JWT_SECRET:?}}"
    fi
    export MCOT_SEARCH_API_KEY MCOT_SEARCH_JWT_SECRET

    if ! managed service; then
        stop_managed ngrok >/dev/null
        launch service "$run_dir/service.log" env -u NGROK_AUTHTOKEN bash "$entry" _serve-locked
        if managed service; then
            printf '%s %s\n' "$pid" "$MCOT_MODEL_NAME" > "$runtime/service.model"
        fi
    fi
    if managed service; then printf 'service PID %s | %s\n' "$pid" "$log"; fi
    if ! wait_local; then
        stop_managed ngrok >/dev/null
        stop_managed service >/dev/null
        exit 1
    fi
    smoke_status=0
    smoke nội-bộ "$local_url" || smoke_status=1

    if (( ${#missing[@]} )); then exit "$smoke_status"; fi

    domain=${NGROK_DOMAIN#https://}
    domain=${domain%/}
    if ! [[ $domain =~ ^([a-zA-Z0-9]([a-zA-Z0-9-]*[a-zA-Z0-9])?\.)+[a-zA-Z0-9]([a-zA-Z0-9-]*[a-zA-Z0-9])?$ ]]; then
        check "NGROK_DOMAIN phải là hostname hoặc HTTPS base URL."
        exit 2
    fi
    https_url="https://${domain,,}"
    ngrok_bin=$(command -v ngrok) || {
        check "Thiếu ngrok CLI. Cài vào /workspace/.local/bin hoặc đặt trong PATH."
        exit 1
    }
    if managed ngrok && [[ $(cat "$runtime/ngrok-url" 2>/dev/null || true) != "$https_url" ]]; then
        stop_managed ngrok >/dev/null
    fi
    rm -f -- "$runtime/https-verified"
    if ! managed ngrok; then
        # Use an isolated agent config and redact the token from agent diagnostics.
        printf 'version: 3\nagent:\n  web_addr: 127.0.0.1:4040\n' > "$run_dir/ngrok.yml"
        launch ngrok "$run_dir/ngrok.log" env -u MCOT_SEARCH_API_KEY -u MCOT_SEARCH_JWT_SECRET bash -c '
        exec "$@" > >(python3 -u -c "import os, sys
token = os.environ[\"NGROK_AUTHTOKEN\"]
for line in sys.stdin:
    print(line.replace(token, \"[REDACTED]\"), end=\"\")") 2>&1
    ' bash "$ngrok_bin" http 127.0.0.1:8000 --config "$run_dir/ngrok.yml" --url "$https_url" \
            --inspect=false --log=stdout --log-level=info
        printf '%s\n' "$https_url" > "$runtime/ngrok-url"
    fi
    if managed ngrok; then printf 'ngrok PID %s | %s\n' "$pid" "$log"; fi
    deadline=$((SECONDS + ${MCOT_NGROK_READY_TIMEOUT:-90}))
    while managed ngrok && (( SECONDS < deadline )); do
        if curl -qfsS --noproxy '*' --max-time 3 http://127.0.0.1:4040/api/tunnels 2>/dev/null |
            python3 -c 'import json, sys
try:
    ready = any(t.get("public_url") == sys.argv[1] and
                t.get("config", {}).get("addr", "").removeprefix("http://") == "127.0.0.1:8000"
                for t in json.load(sys.stdin)["tunnels"])
except (ValueError, KeyError):
    ready = False
sys.exit(0 if ready else 1)' "$https_url" &&
            curl -qfsS --max-time 8 -H 'ngrok-skip-browser-warning: true' "$https_url/openapi.json" >/dev/null 2>&1; then
            check "ngrok / HTTPS: sẵn sàng"
            if smoke HTTPS "$https_url"; then
                printf '%s %s\n' "$pid" "$https_url" > "$runtime/https-verified"
                printf '%s\n' "$https_url"
                exit "$smoke_status"
            fi
            exit 1
        fi
        sleep 2
    done
    check "ngrok / HTTPS: agent đã thoát hoặc hết thời gian chờ domain."
    stop_managed ngrok >/dev/null
    exit 1
}

launch_runtime() {
    export PYTHONPATH="" PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
    export MCOT_DATA_DIR="${MCOT_DATA_DIR:-$HOME/mcot-data}" MCOT_RESULTS_DIR="${MCOT_RESULTS_DIR:-$HOME/mcot-results}"
    export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
    mkdir -p "$MCOT_RESULTS_DIR"
    backend="$PWD/.venvs/backend/bin/python"
    task="${1:-serve}"
    if [[ $# -gt 0 ]]; then shift; fi
    case "$task" in
        bench-qwen) exec "${MCOT_QWEN_ENV_DIR:-.venvs/qwen-bench}/bin/python" -u server/benchmarks/qwen.py ;;
        validate)
            for option in "$@"; do
                if [[ "$option" == --check-only || "$option" == --help || "$option" == -h ]]; then
                    exec python3 -u server/validate.py "$@"
                fi
            done
            ;;
        serve|bench-pipeline) ;;
        *) echo "Invalid runtime task" >&2; exit 2 ;;
    esac
    # Keep the existing GPTQ VRAM budget across GPU sizes.
    total=$(nvidia-smi --id=0 --query-gpu=memory.total --format=csv,noheader,nounits)
    export MCOT_VLLM_GPU_MEMORY_UTILIZATION="${MCOT_VLLM_GPU_MEMORY_UTILIZATION:-$(awk -v mib="$total" 'BEGIN {printf "%.4f",12288/mib}')}"
    export MCOT_BATCH_SIZE="${MCOT_BATCH_SIZE:-2}"
    if ! [[ $MCOT_BATCH_SIZE =~ ^([1-9]|1[0-6])$ ]]; then
        echo "MCOT_BATCH_SIZE must be an integer from 1 to 16." >&2
        exit 2
    fi
    # A Pod template can already own 8001 on IPv4. IPv6 loopback can use the same port.
    if [[ -z ${MCOT_VLLM_HOST:-} && -r /workspace/.mcot-vllm-host ]]; then
        read -r MCOT_VLLM_HOST < /workspace/.mcot-vllm-host
    fi
    export MCOT_VLLM_HOST="${MCOT_VLLM_HOST:-127.0.0.1}"
    case "$MCOT_VLLM_HOST" in
        127.0.0.1) vllm_address=127.0.0.1 ;;
        ::1) vllm_address='[::1]' ;;
        *) echo "MCOT_VLLM_HOST must be 127.0.0.1 or ::1." >&2; exit 2 ;;
    esac
    export MCOT_VLLM_LOCAL_URL="http://$vllm_address:8001/v1"
    proxy_exclusions=${no_proxy:-${NO_PROXY:-}}
    export NO_PROXY="${proxy_exclusions:+$proxy_exclusions,}localhost,127.0.0.1,::1"
    export no_proxy="$NO_PROXY"
    export MCOT_CATEGORY="${MCOT_CATEGORY:-toptee}"
    if [[ $task == serve || $task == bench-pipeline ]]; then
        case "$MCOT_CATEGORY" in
            dress) gallery="$MCOT_DATA_DIR/mcot-vectors/gallery_dress_vectors.pt" ;;
            toptee) gallery="$MCOT_DATA_DIR/mcot-vectors-toptee/gallery_toptee_vectors.runtime.pt" ;;
            *) echo "MCOT_CATEGORY must be dress or toptee." >&2; exit 2 ;;
        esac
        export MCOT_GALLERY_PATH="${MCOT_GALLERY_PATH:-$gallery}"
        if [[ $MCOT_CATEGORY == toptee && $MCOT_GALLERY_PATH == "$gallery" ]]; then
            source_gallery="$MCOT_DATA_DIR/mcot-vectors-toptee/gallery_toptee_vectors.pt"
            [[ -s $source_gallery ]] || { echo "Missing Kaggle gallery: $source_gallery. Run server/run.sh setup data." >&2; exit 1; }
            if [[ ! -s $gallery || $source_gallery -nt $gallery ]]; then
                bash "$entry" setup data gallery "$source_gallery" "$gallery"
            fi
        fi
    fi
    if [[ "$task" == bench-pipeline ]]; then exec "$backend" -u server/benchmarks/pipeline.py; fi
    weights="$MCOT_DATA_DIR/mcot-mvs-weights-full"
    export MCOT_SAM_CHECKPOINT="${MCOT_SAM_CHECKPOINT:-$weights/sam2.1_hiera_large.pt}"
    export MCOT_RAM_CHECKPOINT="${MCOT_RAM_CHECKPOINT:-$weights/ram_plus_swin_large_14m.pth}"
    artifacts=("$MCOT_SAM_CHECKPOINT" "$MCOT_RAM_CHECKPOINT")
    endpoints=("$MCOT_VLLM_HOST" 8001)
    if [[ "$task" == serve ]]; then
        : "${MCOT_SEARCH_API_KEY:?Export MCOT_SEARCH_API_KEY}" "${MCOT_SEARCH_JWT_SECRET:?Export MCOT_SEARCH_JWT_SECRET}"
        export MCOT_CIR_CHECKPOINT="${MCOT_CIR_CHECKPOINT:-$weights/$MCOT_CATEGORY.pt}"
        artifacts+=("$MCOT_CIR_CHECKPOINT" "$MCOT_GALLERY_PATH")
        endpoints+=("${MCOT_BIND_HOST:-127.0.0.1}" 8000)
    fi
    for path in "${artifacts[@]}"; do
        [[ -s "$path" ]] || { echo "Missing artifact: $path" >&2; exit 1; }
    done
    "$backend" - "${endpoints[@]}" <<'PY'
import socket
import sys
for host, port in zip(sys.argv[1::2], sys.argv[2::2]):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, int(port)))
        except OSError as error:
            raise SystemExit(f"Cannot bind {host} port {port}: {error}") from error
PY
    children=()
    cleanup() {
        for pid in "${children[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
        for ((i=0; i<15; i++)); do
            local alive=0
            for pid in "${children[@]}"; do
                if kill -0 -- "-$pid" 2>/dev/null; then alive=1; fi
            done
            (( alive )) || break
            sleep 1
        done
        for pid in "${children[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
        wait || true
    }
    trap cleanup EXIT
    trap 'exit 130' INT TERM
    setsid bash "$entry" _vllm & children+=("$!")
    deadline=$((SECONDS + ${MCOT_STARTUP_TIMEOUT:-1200}))
    until curl -qfsS --noproxy '*' --max-time 3 "$MCOT_VLLM_LOCAL_URL/models" >/dev/null 2>&1; do
        kill -0 "${children[0]}" || { echo "vLLM exited; see log above" >&2; exit 1; }
        (( SECONDS < deadline )) || { echo "vLLM startup deadline exceeded" >&2; exit 1; }
        sleep 2
    done
    if [[ "$task" == validate ]]; then
        export MCOT_VLLM_BASE_URL="$MCOT_VLLM_LOCAL_URL"
        export MCOT_VLLM_API_KEY="EMPTY"
        setsid "$backend" -u server/validate.py "$@" &
        children+=("$!")
        wait "${children[1]}"
        exit
    fi
    export MCOT_VLLM_BASE_URL="${MCOT_VLLM_BASE_URL:-$MCOT_VLLM_LOCAL_URL}"
    setsid "$backend" -m uvicorn app:app --app-dir server --workers 1 --host "${MCOT_BIND_HOST:-127.0.0.1}" --port 8000 &
    children+=("$!")
    wait -n "${children[@]}"
}

launch_vllm() {
    export CUDA_VISIBLE_DEVICES="${MCOT_VLLM_GPU:-0}" VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=XFORMERS
    args=()
    if [[ -n ${MCOT_MODEL_REVISION:-} ]]; then
        args+=(--revision "$MCOT_MODEL_REVISION")
    fi
    if [[ ${MCOT_BENCHMARK:-0} == 1 ]]; then
        args+=(--generation-config vllm --no-enable-prefix-caching --disable-mm-preprocessor-cache --enable-prompt-tokens-details)
    fi
    local model="${MCOT_MODEL_NAME:-$default_model}"
    if [[ ${model,,} == *gptq* ]]; then
        args+=(--quantization gptq)
    fi
    exec .venvs/vllm/bin/vllm serve "$model" \
        --host "${MCOT_VLLM_HOST:-127.0.0.1}" --port 8001 --dtype half --enforce-eager \
        --max-model-len 2048 --max-num-seqs "${MCOT_BATCH_SIZE:-2}" \
        --gpu-memory-utilization "${MCOT_VLLM_GPU_MEMORY_UTILIZATION:?Use server/run.sh}" \
        --limit-mm-per-prompt '{"image":1,"video":0}' --mm-processor-kwargs '{"max_pixels":262144}' "${args[@]}"
}

validate_all() {
    init_runtime
    runpod_env
    export MCOT_BATCH_SIZE=4 MCOT_BENCHMARK=0
    unset MCOT_RAM_CHECKPOINT MCOT_SAM_CHECKPOINT

    MCOT_RESULTS_DIR=$(new_run_dir section-4)
    {
        run_info
        printf 'model=%s\nsplit=val\nbatch=4\n' "${MCOT_MODEL_NAME:-hfl/Qwen2.5-VL-3B-Instruct-GPTQ-Int4}"
    } > "$MCOT_RESULTS_DIR/run-info.txt"
    printf 'Kết quả validation %s\n' "$MCOT_RESULTS_DIR"

    categories=(dress shirt toptee)
    ready=()
    failed=0
    status="$MCOT_RESULTS_DIR/status.tsv"
    printf 'category\tcheck_only\tvalidation\tlog\n' > "$status"
    for category in "${categories[@]}"; do
        log="$MCOT_RESULTS_DIR/$category.check.log"
        if bash "$entry" validate "$category" --batch-size 4 --check-only > "$log" 2>&1; then
            ready+=("$category")
            printf '%s check-only: ok | %s\n' "$category" "$log"
        else
            printf '%s\tfailed\tskipped\t%s\n' "$category" "$log" >> "$status"
            printf '%s check-only: thất bại, chặn validation | %s\n' "$category" "$log"
            failed=1
        fi
    done
    (( ${#ready[@]} )) || exit 1

    blocker=
    if ! lock_gpu; then
        blocker='GPU đang được một bước MCoT khác sử dụng.'
    elif ! gpu_jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); then
        blocker='Không đọc được tiến trình CUDA từ nvidia-smi.'
    elif [[ -n $gpu_jobs ]]; then
        blocker='GPU có tiến trình CUDA đang chạy.'
    elif ! service_env_ready; then
        blocker='Thiếu môi trường backend hoặc vLLM. Chạy server/run.sh setup service.'
    fi

    for category in "${ready[@]}"; do
        log="$MCOT_RESULTS_DIR/$category.validation.log"
        if [[ -n $blocker ]]; then
            printf '%s\n' "$blocker" > "$log"
            result=blocked
        elif bash "$entry" validate "$category" --batch-size 4 > "$log" 2>&1; then
            result=ok
        else
            result=failed
        fi
        printf '%s\tok\t%s\t%s\n' "$category" "$result" "$log" >> "$status"
        printf '%s validation: %s | %s\n' "$category" "$result" "$log"
        if [[ $result != ok ]]; then failed=1; fi
    done

    find "$MCOT_RESULTS_DIR" -type f \( -name 'fashioniq_recall.csv' -o -name '*.json' \) -print
    exit "$failed"
}

benchmark_pipeline() {
    init_runtime
    runpod_env
    MCOT_RESULTS_DIR=$(new_run_dir section-5)
    log="$MCOT_RESULTS_DIR/benchmark.log"
    printf 'Kết quả benchmark %s\nLog %s\n' "$MCOT_RESULTS_DIR" "$log"
    run_info > "$log"

    if ! lock_gpu; then
        printf 'GPU đang được một bước MCoT khác sử dụng.\n' | tee -a "$log" >&2
        exit 1
    fi
    if ! service_env_ready; then
        printf 'Thiếu môi trường backend hoặc vLLM. Chạy server/run.sh setup service.\n' | tee -a "$log" >&2
        exit 1
    fi

    exit_code=0
    bash "$entry" _benchmark-pipeline >> "$log" 2>&1 || exit_code=$?
    # pipeline.py validates the CSV files and exits nonzero on incomplete measurements.
    sed -n 's/^\[summary\] //p' "$log"
    if (( exit_code != 0 )); then
        printf 'Benchmark thất bại (mã %s). Xem %s\n' "$exit_code" "$log" >&2
        tail -n 15 "$log" >&2
    fi
    find "$MCOT_RESULTS_DIR" -name runtime-cache -prune -o -type f \
        \( -name '*.csv' -o -name '*.json' -o -name '*.jsonl' -o -name '*.log' \) -print
    exit "$exit_code"
}

benchmark_qwen() {
    case "${1:-}" in
        --evaluate)
            (( $# == 1 )) || { usage >&2; return 2; }
            export MCOT_QWEN_VRAM_REPEATS="${MCOT_QWEN_VRAM_REPEATS:-3}"
            [[ $MCOT_QWEN_VRAM_REPEATS =~ ^[1-5]$ ]] || {
                printf 'MCOT_QWEN_VRAM_REPEATS must be between 1 and 5.\n' >&2
                return 2
            }
            ;;
        --scores)
            (( $# == 3 )) || { usage >&2; return 2; }
            cd -- "$caller_dir"
            exec python3 "$repo/server/benchmarks/qwen_report.py" "$2" "$3"
            ;;
        '') (( $# == 0 )) || { usage >&2; return 2; } ;;
        *) usage >&2; return 2 ;;
    esac
    init_runtime
    runpod_env qwen

    if ! lock_gpu; then
        printf 'GPU đang được một tác vụ MCoT sử dụng. Dừng service bằng bash server/run.sh serve stop trước khi đo.\n' >&2
        exit 1
    fi

    nvidia-smi -i 0 --query-gpu=name,memory.total,driver_version --format=csv
    gpu_jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n "${gpu_jobs//[[:space:]]/}" ]]; then
        printf 'GPU 0 đang có tiến trình CUDA. Dừng các tác vụ đang chạy trước khi đo.\n' >&2
        exit 1
    fi

    if [[ -z "${MCOT_QUERY_FILE:-}" ]] && ! bash "$entry" setup data --check --images-only; then
        bash "$entry" setup data --images-only
    fi

    python="${MCOT_QWEN_ENV_DIR:-.venvs/qwen-bench}/bin/python"
    if [[ ! -x $python ]] || ! "$python" -c '
from importlib.metadata import version
assert version("vllm").split("+")[0] == "0.10.2"
assert version("bitsandbytes") == "0.46.1"
version("nvidia-ml-py")
import pynvml
'; then
        bash "$entry" setup qwen-bench
    fi
    "$python" -c 'import torch; assert torch.cuda.device_count() == 1; torch.empty(1, device="cuda")'

    MCOT_RESULTS_DIR=$(new_run_dir qwen-tables)
    printf 'Thư mục kết quả và log %s\n' "$MCOT_RESULTS_DIR"
    bash "$entry" _benchmark-qwen 2>&1 | tee "$MCOT_RESULTS_DIR/benchmark.log"
}


command="${1:---help}"
if (( $# )); then shift; fi
if [[ ${1:-} == --help && $command != validate ]]; then usage; exit 0; fi
case "$command" in
    -h|--help|help) usage ;;
    setup) setup_command "$@" ;;
    serve) if [[ ${1:-} == --model ]]; then serve_command start "$@"; else serve_command "$@"; fi ;;
    validate)
        if (( $# )); then launch_runtime validate "$@"; else validate_all; fi
        ;;
    benchmark-pipeline)
        (( $# == 0 )) || { usage >&2; exit 2; }
        benchmark_pipeline
        ;;
    benchmark-qwen) benchmark_qwen "$@" ;;
    _serve-locked)
        init_runtime
        lock_gpu || { echo "GPU đang được một bước MCoT khác sử dụng." >&2; exit 1; }
        launch_runtime serve
        ;;
    _benchmark-pipeline) launch_runtime bench-pipeline ;;
    _benchmark-qwen) launch_runtime bench-qwen ;;
    _vllm) launch_vllm ;;
    *) usage >&2; exit 2 ;;
esac
