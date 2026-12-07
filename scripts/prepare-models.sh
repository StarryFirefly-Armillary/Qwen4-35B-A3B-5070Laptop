#!/usr/bin/env bash
# 从下载好的 GGUF 生成运行包：trunk / IQ pack / 专家热度表 / DFlash2 草稿包
#
# 用法：
#   bash prepare-models.sh /path/to/downloads
#
# 期望的目录结构（arg 目录下）：
#   weights/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
#   weights/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
#   weights/RadixArk/model.safetensors
#   weights/RadixArk/config.json
#
# 产出（$MODEL_ROOT 下）：trunk-iq4-xs-40.gguf / pack-iq4-xs-40/ /
#   expert-profile-{iq4,baseline}.bin / dflash2-{q4,selector-q4}.pack
#
# 注意：不建 engram 软链。profile 的 --ple-gguf 直接指向 shard2 原件，
#       省掉一次 10 GB 拷贝，也避免 Windows 上 ln -s 不可靠的问题。
set -euo pipefail

SRC="${1:-}"
STRATA_ROOT="${STRATA_ROOT:-$HOME/qwen4-strata}"
REFERENCE_REPO="${REFERENCE_REPO:-$HOME/qwen4-config}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/qwen4-models}"

[ -d "$SRC" ] || { echo "用法: $0 <下载目录>"; exit 1; }
TOOLS="$STRATA_ROOT/terminal/tools"
PY="${PYTHON_BIN:-$REFERENCE_REPO/.venv/bin/python}"
GGUF="$SRC/weights/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS"
mkdir -p "$MODEL_ROOT/runtime"

step() { printf '\n\033[1;36m===== %s =====\033[0m\n' "$*"; }

step "1/4 拆出 40 层主干"
[ -f "$MODEL_ROOT/trunk-iq4-xs-40.gguf" ] || \
  "$PY" "$TOOLS/qwen4_split_gguf.py" --gguf "$GGUF-00001-of-00002.gguf" \
      --out "$MODEL_ROOT/trunk-iq4-xs-40.gguf"

step "2/4 生成专家运行包（含 tokenizer）"
[ -d "$MODEL_ROOT/pack-iq4-xs-40" ] || \
  "$PY" "$TOOLS/iq_pack.py" --gguf "$MODEL_ROOT/trunk-iq4-xs-40.gguf" \
      --out "$MODEL_ROOT/pack-iq4-xs-40" --compat-bf16

step "3/4 布置专家热度表（来自参考配置仓库）"
cp -f "$REFERENCE_REPO/profiles/q4/expert-profile-iq4.bin" "$MODEL_ROOT/"
cp -f "$REFERENCE_REPO/profiles/q4/expert-profile-baseline.bin" "$MODEL_ROOT/"

step "4/4 生成 DFlash2 草稿包"
if [ ! -f "$MODEL_ROOT/dflash2-selector-q4.pack" ]; then
    "$PY" "$TOOLS/dflash2_pack.py" \
        "$SRC/weights/RadixArk/model.safetensors" \
        "$SRC/weights/RadixArk/config.json" \
        "$MODEL_ROOT/dflash2-q4.pack" --q4_0
    "$PY" "$TOOLS/dflash2_pack.py" --convert-selector \
        "$MODEL_ROOT/dflash2-q4.pack" "$MODEL_ROOT/dflash2-selector-q4.pack"
fi

echo
echo "=== 产物 ==="
ls -lh "$MODEL_ROOT" | grep -vE "^total|runtime|vision"
du -sh "$MODEL_ROOT/pack-iq4-xs-40" "$MODEL_ROOT/trunk-iq4-xs-40.gguf" 2>/dev/null
