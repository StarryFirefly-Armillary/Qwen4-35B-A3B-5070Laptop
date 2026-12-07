#!/usr/bin/env bash
# 在 WSL2 (Ubuntu 24.04) 内构建带 Qwen4-DFlash2 补丁的 Strata 引擎
#
# 前置：WSL 里能跑 nvidia-smi；已安装 sudo/apt 可用
# 用法：
#   bash setup-wsl.sh
#
# 环境变量：
#   STRATA_ROOT     引擎源码/构建根目录      ($HOME/qwen4-strata)
#   REFERENCE_REPO  参考配置仓库（提供补丁） ($HOME/qwen4-config)
#   CUDA_VER        CUDA 版本               (13.2)
#   CUDA_ARCH       CUDA 目标架构           (120)
#   BUILD_JOBS      并行编译数              (16)
set -euo pipefail

STRATA_ROOT="${STRATA_ROOT:-$HOME/qwen4-strata}"
REFERENCE_REPO="${REFERENCE_REPO:-$HOME/qwen4-config}"
CUDA_VER="${CUDA_VER:-13.2}"
CUDA_ARCH="${CUDA_ARCH:-120}"
BUILD_JOBS="${BUILD_JOBS:-16}"

ENGINE_URL="${ENGINE_URL:-https://github.com/saatvik-viniak/Strata.git}"
ENGINE_COMMIT="${ENGINE_COMMIT:-18d4670a1a0bd08a683dfff98c446feaa86dc739}"
REFERENCE_URL="${REFERENCE_URL:-https://github.com/Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop.git}"

step() { printf '\n\033[1;36m===== %s =====\033[0m\n' "$*"; }

step "0 环境体检"
command -v nvidia-smi >/dev/null || { echo "WSL 内看不到 nvidia-smi：检查 Windows 驱动 / GPU 直通"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
echo "CPU $(nproc) 线程 / 内存 $(free -g | awk '/^Mem:/{print $2}') GB"

step "1 构建依赖"
sudo apt-get update -y
sudo apt-get install -y build-essential cmake ninja-build git curl wget \
    python3-venv python3-pip pkg-config patch

step "2 CUDA ${CUDA_VER}（必须用 wsl-ubuntu 源，桌面版 Linux 源在 WSL 下不可用）"
if [ ! -x "/usr/local/cuda-${CUDA_VER}/bin/nvcc" ]; then
    wget -q -O /tmp/cuda-keyring.deb \
        "https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb"
    sudo dpkg -i /tmp/cuda-keyring.deb
    sudo apt-get update -y
    sudo apt-get install -y "cuda-toolkit-${CUDA_VER/./-}"
fi
export CUDA_ROOT="/usr/local/cuda-${CUDA_VER}"
"$CUDA_ROOT/bin/nvcc" --version | tail -2

step "3 取源码"
if [ ! -d "$STRATA_ROOT/.git" ]; then
    git clone --filter=blob:none --no-checkout "$ENGINE_URL" "$STRATA_ROOT"
    git -C "$STRATA_ROOT" checkout --detach "$ENGINE_COMMIT"
fi
if [ ! -d "$REFERENCE_REPO/patches" ]; then
    git clone "$REFERENCE_URL" "$REFERENCE_REPO"
fi

step "4 打补丁（顺序不能变）"
PATCHES=(strata-qwen4-dflash2-pr-7797 qwen4-iq2-down-support qwen4-dflash2-config qwen4-512k-optimization)
cd "$STRATA_ROOT"
for p in "${PATCHES[@]}"; do
    if git apply --check "$REFERENCE_REPO/patches/$p.patch" 2>/dev/null; then
        git apply "$REFERENCE_REPO/patches/$p.patch"
        echo "  applied  $p"
    else
        echo "  已应用或冲突: $p"; git apply --check --reverse "$REFERENCE_REPO/patches/$p.patch" 2>/dev/null && echo "  （已应用，跳过）" || exit 1
    fi
done

step "5 Python 环境"
cd "$REFERENCE_REPO"
[ -d .venv ] || python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r "$STRATA_ROOT/terminal/requirements.txt"

step "6 编译（CUDA_ARCH=${CUDA_ARCH}）"
export CUDA_ARCH CUDA_HOST_CXX=/usr/bin/g++
export STRATA_BUILD_DIR="$STRATA_ROOT/build-q4lite"
export BUILD_JOBS
bash "$REFERENCE_REPO/scripts/build-q4.sh"

step "7 核对"
ls -l "$STRATA_BUILD_DIR/strata"
cuobjdump --list-elf "$STRATA_BUILD_DIR/strata" 2>/dev/null | grep -c "sm_${CUDA_ARCH}" \
    | sed "s/^/含 sm_${CUDA_ARCH} cubin 数量: /"
echo
echo "下一步：bash setup-vision.sh（视觉）与 bash migrate-models.sh（搬模型）"
