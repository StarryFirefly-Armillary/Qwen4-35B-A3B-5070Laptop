#!/usr/bin/env bash
# 构建 CPU 版读图程序（strata-vision-own），把 mmproj 放进模型目录
#
# 用法：
#   bash setup-vision.sh /path/to/mmproj-BF16.gguf
#
# 说明：小于 24 GB 显存的卡建议用 CPU 版读图（官方建议），
#       不占显存，代价是每张图编码几秒。
set -euo pipefail

MMPROJ_SRC="${1:-}"
STRATA_ROOT="${STRATA_ROOT:-$HOME/qwen4-strata}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/qwen4-models}"

[ -f "$MMPROJ_SRC" ] || { echo "用法: $0 /path/to/mmproj-BF16.gguf"; exit 1; }

echo "=== 编译 strata-vision-own（纯 C++17，约 15 秒） ==="
cd "$STRATA_ROOT"
cmake -S terminal/tools/vision/own -B build-vision -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision -j"$(nproc)"

echo "=== 布置 mmproj ==="
mkdir -p "$MODEL_ROOT/vision"
cp -f "$MMPROJ_SRC" "$MODEL_ROOT/vision/mmproj-BF16.gguf"

echo "=== 自检（应输出 READY <n_embd> own） ==="
timeout 180 "$STRATA_ROOT/build-vision/strata-vision-own" \
    --mmproj "$MODEL_ROOT/vision/mmproj-BF16.gguf" \
    --model "$MODEL_ROOT/trunk-iq4-xs-40.gguf" < /dev/null

echo
echo "在 profile 里确认有 vision 段："
cat <<'EOF'
  "vision": {
    "exe": "<STRATA_ROOT>/build-vision/strata-vision-own",
    "mmproj": "<MODEL_ROOT>/vision/mmproj-BF16.gguf",
    "model": "<MODEL_ROOT>/trunk-iq4-xs-40.gguf",
    "threads": 12
  }
EOF
