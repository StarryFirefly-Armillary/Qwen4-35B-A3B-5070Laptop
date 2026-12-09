#!/usr/bin/env bash
# 三档统一启动入口：bash serve-tier.sh 32k|128k|512k
#
# 环境变量（都可选，括号是默认值）：
#   STRATA_ROOT   引擎源码/构建根目录      ($HOME/qwen4-strata)
#   MODEL_ROOT    模型根目录               ($HOME/qwen4-models)
#   PROFILE_DIR   profile 所在目录         (<本仓库>/profiles)
#   STRATA_API_KEY  API 密钥（必填，无默认值）
#   HOST / PORT   (127.0.0.1 / 18086)
set -euo pipefail

TIER="${1:-}"
case "$TIER" in
    32k|64k|128k|262k|512k) ;;
    *) echo "用法: $0 32k|64k|128k|512k"; exit 2 ;;
esac

REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
STRATA_ROOT="${STRATA_ROOT:-$HOME/qwen4-strata}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/qwen4-models}"
PROFILE_DIR="${PROFILE_DIR:-$REPO_DIR/profiles}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18086}"

: "${STRATA_API_KEY:?请先导出 STRATA_API_KEY（本脚本不内置密钥）}"

PROFILE="$PROFILE_DIR/run-${TIER}.json"
# 0.1.77 since 2026-12-09; keep 0.1.76 in place and pass STRATA_ENGINE to roll back
ENGINE="${STRATA_ENGINE:-$HOME/qwen4-engine/0.1.77/strata}"
SERVER="$STRATA_ROOT/terminal/serve/server.py"

[ -x "$ENGINE" ] || { echo "引擎缺失: $ENGINE（或用 STRATA_ENGINE 指定）"; exit 1; }
[ -f "$PROFILE" ] || { echo "profile 缺失: $PROFILE（先跑 profiles/gen-profiles.py）"; exit 1; }
[ -f "$MODEL_ROOT/dflash2-selector-q4.pack" ] || { echo "DFlash2 包缺失: $MODEL_ROOT/dflash2-selector-q4.pack"; exit 1; }
mkdir -p "$MODEL_ROOT/runtime"

CTX=$(python3 -c "import json,sys;a=json.load(open(sys.argv[1]))['args'];print(a[a.index('--max-context')+1])" "$PROFILE")

echo "=============================================="
echo " Qwen4-35B-A3B  tier=$TIER  context=$CTX"
echo " http://$HOST:$PORT/v1"
echo " 首次加载需 1-3 分钟（读 19 GB 主干 + 铺专家进内存）"
echo "=============================================="

cd "$STRATA_ROOT"
export PYTHONPATH="$STRATA_ROOT/terminal"

# Python 依赖装在参考配置仓库的 venv 里；若你有独立环境，改成自己的解释器
PY="${PYTHON_BIN:-$HOME/qwen4-config/.venv/bin/python}"
[ -x "$PY" ] || { echo "Python 环境不存在: $PY"; exit 1; }

exec "$PY" -u "$SERVER" \
    --engine strata --config "$PROFILE" \
    --host "$HOST" --port "$PORT" --api-key "$STRATA_API_KEY"
