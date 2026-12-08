# Qwen4-35B-A3B on RTX 5070 Laptop (8 GB VRAM)

在 **8 GB 显存**的笔记本上把 **Qwen4-35B-A3B（MoE，总参数 35B、激活 3B）** 跑起来，带 **DFlash2 草稿加速**、**512K 上下文**和**视觉读图**，并给出五档实测参数与踩坑记录。

引擎是 [Strata](https://github.com/saatvik-viniak/Strata)。参考配置来自
[sisyphbaous-dt-project/qwen4-35b-a3b-strata-4070laptop](https://github.com/Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop)，
本仓库记录的是在**另一套硬件**（Blackwell sm_120 + 无 AVX-512 的 CPU）上重新走通的过程与实测差异。

---

## 1. 成果

| 档位 | 上下文 | 短上下文解码 | 长上下文实测 | 定位 |
| --- | ---: | ---: | ---: | --- |
| 32K | 32,768 | **90–95 tok/s** | 2.6 万 token → **94.3** | 日常问答、写代码 |
| 64K | 65,536 | **100–104 tok/s** | 5.2 万 → **103.2** | 3–5 万字文档 |
| 128K | 131,072 | 76–77 tok/s | 10.4 万 → **76.4** | 中型仓库、整本长文档 |
| 262K | 262,144 | 63 tok/s | 18.8 万 → **63.2** | 长篇技术文档、检索 |
| 512K | 524,288 | 20–23 tok/s | 23.0 万 → **23.2**（中位，波动 11–41，k8v4） | 超大材料一次塞入 |

> 短上下文与长上下文差得多，两个口径不要混着看：下文第 7 节有完整的长上下文实测表。

其他能力：

- **视觉读图**：CPU 读图器，不占显存，每张图编码数秒
- **DFlash2 草稿器**：占用 242 MiB 显存，接受率 66–82%
- **OpenAI / Anthropic 兼容接口**：`/v1/chat/completions`、`/v1/messages`

---

## 2. 硬件与环境

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA RTX 5070 Laptop, 8 GB, **compute capability 12.0 (sm_120)** |
| CPU | 异构 24 线程（8 P-core + 16 E-core），**无 AVX-512** |
| 内存 | 31.4 GB |
| 系统 | Windows 11 + WSL2 (Ubuntu 24.04) |
| 驱动 | 621.24 |
| CUDA | 13.2（WSL 专用源） |
| 引擎 | Strata **0.1.76**（官方 Linux CUDA 13 包，`archs 75;86;89;120`，无需补丁） |

模型：`unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-IQ4_XS`（约 30.6 GiB，两分片）。

---

## 3. 三个关键决策

### 3.1 从自编 0.1.73 迁到官方 0.1.76

最初只能用自编 0.1.73：当时官方预编译包（0.1.75.1）把 Flash-Next 草稿器的形状硬编码，
拒绝 Qwen4 的 DFlash2 包（`the pack's shape is not the Flash-Next drafter`），
只能拿参考仓库的 `pr-7797` + `dflash2-config` 两个补丁自己编。

后来官方 0.1.76 把 `--draft dflash2` 与 `--draft-tap block-input` 收进主干（额外要 `--mtp-draft-vocab`），
逐档实测后**确认值得迁**（同长度 prompt、同机、检索均 5/5）：

| 档（同长度 prompt） | 0.1.73 + spec2 | **0.1.76 + spec4** | 差 |
| --- | ---: | ---: | ---: |
| 32K（2.6 万） | 50.0 | **94.3** | +89% |
| 64K（5.2 万） | 37.2 | **103.2** | +177% |
| 128K（10.4 万） | 44.3 | **76.4** | +73% |
| 262K（18.8 万） | 36.3 | **63.2** | +74% |
| 512K（23 万，k8v4） | 17.0 | 22.4（区间 16–31） | +39% |

另外试过**自编 PR #8693 的分支**（AVX2 寄存器广播 + PLE 预取重叠 + DFlash2 裁剪三处代码改动），
结果不如预期，已回退：

| 档 | 官方 0.1.76 | PR #8693 自编 |
| --- | ---: | ---: |
| 32K（2.6 万） | 94.3 / 72.1 | 97.1 / 94.8 |
| **262K（18.8 万）** | **63.2 / 63.7** | 55.8 / 49.2 |

短上下文略好（但在波动内），长上下文稳定慢 17%——因为那个 PR 的基座是 `main@7f7dda380`（引擎 0.1.75.2），
比 0.1.76 少了一轮长上下文优化，三处小改动补不回来。**结论：继续用官方 0.1.76。**

两个反直觉点：
- **`--spec` 的最优值随引擎反转**：0.1.73 上窗口 2 最好（6 慢 35%），0.1.76 上窗口 4 最好（19K：113 vs 96）。
- **`--kv k8v4` 只在部分档位划算**：32K 上它比 int8 慢（69.5 vs 78.8），512K 上却快 56%（30.6 vs 19.6）。所以 512K 用 k8v4，其余用 int8。

### 3.2 放弃 MTP 草稿器

没有补丁时只能退到官方 MTP。实测两条路都不可行：

| 方案 | 显存 | 结果 |
| --- | ---: | --- |
| MTP Q8 | 1.87 GiB | 加载完只剩 761 MiB，差 0.34 GiB，**引擎直接丢弃草稿层** |
| MTP Q2 轻量 | 327 MiB | 装得下，草稿接受率 20.7%，但**解码从 21.4 掉到 9.1 tok/s** |

Q2 版本变慢的原因是：验证窗口一次要算 6 个 token，未命中显存的专家由 CPU 池承担，而**本机 CPU 只有 AVX2**，多行计算的代价被放大，20% 的接受率换不回来。参考机是 AVX-512，所以那边 MTP 是正收益——**同一套参数换了硬件，结论会反过来**。

### 3.3 主力档位是 32K，不是 512K

512K 档要把 5.16 GiB 的 KV 放到锁页内存里，即使是 35 token 的短对话也照占不误——等于白扣 5 GiB 本可以放专家的内存。实测差距：

| 档位 | 专家常驻 | 解码 |
| --- | ---: | ---: |
| 512K | 10.5 GiB | 16–17 tok/s |
| 32K | 14.5 GiB（**零文件读**） | 50–60 tok/s |

**约 3 倍差距**，而代价只是上下文从 512K 降到 32K。在本机这种"显存小、内存中等"的配置上，**内存容量比指令集更决定速度**。

---

## 4. 目录结构

```
.
├── README.md
├── profiles/
│   ├── gen-profiles.py          # 生成五档 profile（唯一配置源头）
│   └── example-run-32k.json     # 示例，仅作说明
└── scripts/
    ├── serve-tier.sh            # 统一启动入口：serve-tier.sh 32k|64k|128k|262k|512k
    ├── start-32k.cmd            # Windows 双击入口（转调 WSL）
    ├── start-64k.cmd
    ├── start-128k.cmd
    ├── start-262k.cmd
    ├── start-512k.cmd
    ├── setup-wsl.sh             # 装依赖 / CUDA / 取源码 / 打补丁 / 编译
    ├── prepare-models.sh        # GGUF -> trunk / IQ pack / 专家表 / DFlash2 包
    ├── setup-vision.sh          # 编译 CPU 读图器 + 布置 mmproj
    └── bench-tier.py            # 参数 A/B 基准
```

生成的 `profiles/run-*.json` 含本机绝对路径，已在 `.gitignore` 中排除。

**所有脚本都不内置密钥**，`STRATA_API_KEY` 由环境变量传入。

---

## 5. 部署步骤

### 0. 前置

- Windows 11，BIOS/系统已启用虚拟化
- WSL2 可用（`wsl --install --no-distribution` 后重启）
- 磁盘：WSL 虚拟磁盘约 47 GB（CUDA 6.7 + 模型 33 + 构建树 2.5 + 系统）

WSL 内存配置（`%USERPROFILE%\.wslconfig`）：

```ini
[wsl2]
memory=22GB
processors=24
swap=8GB
swapFile=<DRIVE>:\\WSL\\swap.vhdx

[experimental]
autoMemoryReclaim=disabled
sparseVhd=true
```

> 注：WSL 3.x 不识别 `[wsl2]` 段里的 `autoMemoryReclaim` / `sparseVhd`，会报"未知的键"，要放到 `[experimental]` 段。
> `autoMemoryReclaim` 必须关掉——否则 mmap 的冷专家页缓存会被当闲置内存回收，每轮换入都要重读磁盘。

### 1. 导入 Ubuntu

```powershell
wsl --import Ubuntu-24.04 <DRIVE>:\WSL\Ubuntu-24.04 <rootfs.tar.gz> --version 2
```

rootfs 可从 `https://cloud-images.ubuntu.com/wsl/releases/24.04/current/ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz` 下载。

### 2. 验证 GPU 直通

```bash
wsl -d Ubuntu-24.04 -- nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
# 期望：RTX 5070 Laptop ..., 8151 MiB, 12.0
```

### 3. 装引擎（官方 0.1.76 包，不用编译）

```bash
# Linux x86_64 CUDA 13 包（约 685 MB）
curl -L -o q4lite.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.28/strata-q4-lite-0.1.76-linux-x86_64-cuda-cuda13.tar.gz
mkdir -p ~/qwen4-engine/0.1.76 && tar xzf q4lite.tar.gz -C ~/qwen4-engine/0.1.76
~/qwen4-engine/0.1.76/strata --version      # 应输出 strata 0.1.76
```

包里自带 `libcublas.so.13` 等依赖，`archs: 75;86;89;120` 覆盖 sm_120。
**DFlash2 需要 `--mtp-draft-vocab`**，用包里自带的 `terminal/data/draft_vocab.bin` 即可（见 6 节）。

<details>
<summary>附件：从源码自编（旧方案，仅供对照）</summary>

早期官方包拒绝 Qwen4 的 DFlash2，只能用参考仓库的 4 个补丁自编 0.1.73：
`bash ~/qwen4-repo/scripts/setup-wsl.sh`（装依赖 → CUDA 13.2 → 克隆 → 打补丁 → `CUDA_ARCH=120` 编译），
产出 `~/qwen4-strata/build-q4lite/strata`。**0.1.76 起不需要这条路。**
</details>

### 4. 下载模型

```bash
# 约 30.6 GiB，国内建议 ModelScope
# 需要以下文件：
#   weights/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf
#   weights/RadixArk/model.safetensors + config.json      (DFlash2 草稿器)
#   mmproj-BF16.gguf                                      (视觉投影器)
```

### 5. 生成运行包

```bash
export STRATA_ROOT=$HOME/qwen4-strata
export MODEL_ROOT=$HOME/qwen4-models
bash ~/qwen4-repo/scripts/prepare-models.sh /path/to/downloads
```

产出：`trunk-iq4-xs-40.gguf`（19 GB，**专家字节在这里**）、`pack-iq4-xs-40/`（783 MB，索引 + dense）、
`dflash2-selector-q4.pack`、两份专家热度表。

### 6. 视觉（可选）

```bash
bash ~/qwen4-repo/scripts/setup-vision.sh /path/to/downloads/mmproj-BF16.gguf
```

自检输出应为 `READY 2048 own`，stderr 报 `own tower (qwen3vl_merger, 27 layers, width 1152) ... on the CPU`。

### 7. 生成配置并启动

```bash
python3 ~/qwen4-repo/profiles/gen-profiles.py
export STRATA_API_KEY=$(openssl rand -hex 16)
bash ~/qwen4-repo/scripts/serve-tier.sh 32k
```

Windows 侧双击 `scripts\start-32k.cmd` 亦可（需先 `set STRATA_API_KEY=...`，并设置 `REPO_IN_WSL` 指向 WSL 内仓库路径）。

---

## 6. 五档参数

五档只差这四个参数，其余完全一致：

| 参数 | 32K | 64K | 128K | 262K | 512K | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `--max-context` | 32768 | 65536 | 131072 | 262144 | 524288 | 输入+输出合计上限 |
| `--kv-resident` | 不设(=0) | 20480 | 20480 | 20480 | **32768** | KV 留在显存的 cell 数/层 |
| `--resident-budget-gib` | 14.5 | 14 | 13 | 13 | 10.5 | 专家常驻内存预算 |
| `--expert-cache` | **1600** | **1600** | 1000 | **1400** | 1000 | 显存专家槽位（实测结论，见下） |
| `--kv` | int8 | int8 | int8 | int8 | **k8v4** | 只有 512K 档适合 k8v4，见下 |

64K 档为什么也要 `--kv-resident`：它的 KV 约 720 MB，而 32K 档在 1600 槽时显存只剩约 570 MiB，
全塞显存会 OOM。让 20480 cell/层留在显存、其余溢出到锁页内存后，显存占用与 32K 持平。
代价是比 32K 慢：短上下文中约 10–15%（同会话配对 −20% 与 −7%），
长上下文更明显——5.2 万 token 时 37.2 对 50.0（约 −26%）。

其余共有：`--prefill 2048`、**`--spec 4`**（0.1.76 上实测最优）、
`--draft-model` DFlash2 selector 包、`--mtp-draft-vocab terminal/data/draft_vocab.bin`（0.1.76 的 dflash2 必需）、`--vram-reserve-mib 512`、`--ram-keep-gib 2`、
`--adapt-every 12 --adapt-swaps 64 --adapt-decay 0.90`、`--vision`。

### 预填充的 CPU 份额：`STRATA_PREFILL_CPU_SHARE_NT=32`

预填充时 GPU 从内存流专家，22 个 CPU worker 大多闲着。引擎默认只把「≤8 token 的专家」交给 CPU，
放宽到 32 后 CPU 承担更多，实测（18.9K token 的 prompt）：

| 设置 | 预填充 | 首 token | 输出 |
| --- | ---: | ---: | --- |
| 默认（NT=8） | 1536 tok/s | 12.3 s | 基线 |
| **`STRATA_PREFILL_CPU_SHARE_NT=32`** | **1837 tok/s（+20%）** | **10.3 s（−16%）** | 逐字一致 |
| 再加 `STRATA_PREFILL_CPU_SHARE_MAX=6144` | 1495 tok/s | 12.7 s | 一致（**叠加反而抵消**） |

所以只设 NT=32，不要动 MAX。解码速度不受影响（波动范围内）。

另附两个已验证「保持原样」的项：`STRATA_PF_FUSED=0` 是对的（打开融合预填充后 1421 → 1285–1324，慢 6–10%）；
`STRATA_SM120_PERF` 在 0.1.73 已默认生效（不设即为开），无需显式指定。

### 上游 PR 的加速：为什么在我们的机器上复现不了

试过两个上游 PR，都在本机编出来实测：

| PR | 声称 | 本机实测（交替 A/B） |
| --- | --- | --- |
| #8693（AVX2 寄存器 / PLE 预取 / DFlash2 裁剪） | +21% 解码 | 32K +5%（噪声内）；**262K −17%** |
| #8684（sm_80+ 注意力、TC 融合等 opt-in） | +37~47% | 262K 单次 +13%，**交替 4 次后与基线无差异** |

后者的数据特别值得记：同一配置在 262K 档重复测量得到 **58.2 / 67.0 / 68.5 / 68.4**，
基线是 **59.6 / 79.6 / 63.2 / 63.7**——两组完全重叠。**单次 A/B 在这种波动下毫无意义**，
必须先做"无开关 / 有开关"交替各 4 次取中位数，否则会把噪声当成优化。

结论：两个 PR 的收益要么来自它们各自做不到的基座（#8693 是 0.1.75.2），
要么落在这台机器的噪声带里。**继续用官方 0.1.76，不加任何未验证的开关。**

### 混合 P/E 核：`STRATA_POOL_STATIC=0` + `STRATA_L3_PF=0`（+31%）

本机是 8 个 P-core + 16 个 E-core。引擎默认「静态行切片 + L3 预取」同时开，
在混合核上会互相拖累：**快核要等慢核，L3 预取又放大了这个等待**
（上游 issue #7154 记录窄链路系统解码最多 −45%，PR #8693 修的正是这条）。

同一份 26K token prompt、两轮配对：

| 设置 | 解码（两轮） | 5 针检索 |
| --- | ---: | ---: |
| 默认（静态 + L3 预取） | 66.0 / 77.1 | 5/5 |
| **两者都关** | **86.4 / 102.6** | 5/5 |

PR #8693 的做法是「动态池 + 保留 L3 预取」（两者兼容），需要打补丁重编；
官方 0.1.76 尚未合并，所以这里两个都关——拿到大部分收益，代价是放弃 L3 预取。

### 草稿窗口 `--spec` 的实测依据（结论随引擎反转）

**0.1.76（现行）**，19K token 针检索，同会话：

| `--spec` | 解码 | 5 针检索 |
| ---: | ---: | ---: |
| 2 | 88.4 / 96.1 | 5/5 |
| **4** | **96.2 / 113.2** | 5/5 |
| 6 | 88.6 / 97.0 | 5/5 |

**0.1.73（旧方案）**，32K 档短 prompt：

| `--spec` | 解码 | 接受率 |
| ---: | ---: | ---: |
| **2** | **53.9** | 79.8% |
| 4 | 45.9 | 72.1% |
| 6 | 39.8 | 69.4% |

同一套参数在两个引擎上结论相反：旧版窗口 2 最好（宽窗口的验证代价压不住），
新版把验证内核改好了，窗口 4 反而快 18%。**换引擎后必须重测这一项。**

### expert-cache 的实测依据

同会话配对（同 prompt、`max_tokens=200`、取第二轮热态）：

| 变体 | 解码 | 命中率 | 显存余 |
| --- | ---: | ---: | ---: |
| 32K cache 1000 | 42.9 | 59.6% | 1543 MiB |
| 32K cache 1700 | 51.1 | 67.9% | 405 MiB |
| **32K cache 1600** | **55.0 / 59.3 / 59.7** | 77–83% | **569 MiB** |
| 32K + `--expert-cache-per-layer` | 51.2 | 65.8% | 439 MiB |
| 32K + `--adapt-async 1` | 56.2 | 63.0% | 405 MiB |
| 128K cache 1000 | 39.4 | 55.9% | 1519 MiB |
| 128K cache 1250 | 37.0 | 55.6% | 1113 MiB |
| 512K cache 1000 | 18.1 | 54.7% | 929 MiB |
| 512K cache 1250 | **9.8** | 51.2% | 523 MiB |

**1700 槽是显存临界点，降到 1600 反而更快**：1700 槽时只剩 405 MiB 显存，
验证窗口（每轮 6 个 token 的 device arena）会被饿死，甚至启动就报 `verify: the device arena does not fit`；
降到 1600 后余量 569 MiB，32K 档从 45–54 跳到 **55–60 tok/s**，草稿接受率也升到 77–83%。

结论：**只有 32K 档加缓存有收益（+14~19%）**；128K/512K 加缓存在这两档反而更差，
因为那两档 KV 走流式、显存余量只有 0.9–1.5 GB，挤掉预填充和验证缓冲。
`per-layer` 与 `adapt-async` 的差异在噪声范围内，未采纳。

> 注意：**绝对数值在不同会话间波动 20–25%**（受页缓存与自适应层级初始状态影响），
> 判断优劣要看同会话的配对差值，不要看单次数字。

---

## 7. 实测数据

- **PCIe**：主机→显存 28.6 GB/s（PCIe 5.0 x8）
- **CPU 专家内核**：引擎自报 `AVX-2`（无 AVX-512 时自动降级）
- **视觉**：640×400 PNG 约 263 prompt token；预填充 78.5 tok/s、解码 39.1 tok/s
- **KV 流式**：512K 档 `99.2% of block reads hit VRAM`，溢出部分仅 2.4 MiB/轮；
  64K 档 `99.66% of 180120 block reads hit VRAM`
- **引擎启动**：约 30 秒（读 19 GB 主干 + 铺专家进内存）

### 长上下文实测（灌入接近上限的真实 prompt）

| 档 | prompt | 预填充 | TTFT | 解码 | 5 针检索 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 25,993 | 1696 tok/s | 15.3 s | **94.3 tok/s** | 5/5 |
| 64K | 51,823 | 1840 tok/s | 28.2 s | **103.2 tok/s** | 5/5 |
| 128K | 103,693 | 1824 tok/s | 56.9 s | **76.4 tok/s** | 5/5 |
| 262K | 188,323 | 1725 tok/s | 109.2 s | **63.2 tok/s** | 5/5 |
| 512K | 230,323 | 1331 tok/s | 173.0 s | 21.7–23.2 tok/s（中位，区间 11–41） | 5/5 |
| 512K 对照（int8） | 230,323 | 1204 tok/s | 191.4 s | 19.6 tok/s | 5/5 |

预填充在长 prompt 上远快于短 prompt（后者被固定开销主导）：2.6 万 token 只要 15 秒。

### 512K 档的 KV 驻留：20480 → 32768

512K 档 23 万 token 时 KV 命中率 91.7%，每轮约 8% 要回锁页内存读。把 `--kv-resident` 提高能吃回一部分：

| kv-resident | 解码中位数 | 预填充 | 显存余 |
| ---: | ---: | ---: | ---: |
| 20480（原） | 19.7 | 1309 tok/s | 1041 MiB |
| **32768** | **23.2（+18%）** | 1292 tok/s | **945 MiB** |
| 98304 | 23.5 | **1083 tok/s（−17%）** | 431 MiB |

再往上（98304）解码持平，但预填充掉 17%、首 token 多等 30 s，不划算。取 32768。
**注意这档波动极大**：同一配置测出过 11.2 和 41.0，判断必须靠中位数，单次数字别信。

### 512K 档的 KV 压缩（k8v4）

512K 档的瓶颈是 KV 流式：23 万 token 时显存命中率约 82%，每轮约五分之一的 KV 要从锁页内存取。
把 KV 从 `int8` 换成 `k8v4`（V 压到 4 bit，每 cell 从 10.3 MiB/1K 降到 7.96 MiB/1K）后：

| 512K 档，20.7 万 token | 解码 | 预填充 |
| --- | ---: | ---: |
| `--kv int8` | 19.6 tok/s | 1204 tok/s |
| **`--kv k8v4`** | **30.6 tok/s（+56%）** | 1378 tok/s |

代价呢？用「大海捞针」实测（7.9 万 token 材料里埋 5 个独有代号，问它全部列出）：
`int8` 与 `k8v4` **都是 5/5 命中**，长程检索没有观察到精度损失；但预填充从 1297 降到 1123 tok/s
（写 KV 时要量化，慢约 13%），所以 k8v4 是「解码换预填充」的交易。

逐档扫过 k8v4（0.1.76，各档用该档 ~72% 上下文的针检索 prompt）：

| 档 | int8 | k8v4 | 判定 |
| --- | ---: | ---: | --- |
| 32K | **80.6** | 64.8 | ❌ 慢 20% |
| 64K | **60.7** | 54.3（另一轮 67.6） | 噪声，无稳定收益 |
| 128K | **60.7** | 57.1 | ❌ 慢 6% |
| 262K | **47.5** | 46.3 | ≈ 持平 |
| 512K | 19.6 | **30.6** | ✅ **快 56%** |

**结论：只有 512K 档用 k8v4，其余四档保持 int8。** 五档的针检索都是 5/5，未观察到精度差异；
但 V 压到 4 bit 后对"精确抄录长数字"这类任务仍有理论风险，需要时可临时切回 int8。

同时试过提高 `--kv-resident` 让更多 KV 留显存，但 512K 档的显存余量只有 929 MiB，
提到 64K/96K cell 会让专家缓存连启动都挤不下（引擎警告 `requests may stall`），
解码反而掉到 9.2 / 5.4 tok/s；`--vram-elastic` 也会把缓存自动砍到 576 槽，同样更慢。

KV 流式的显存命中率随上下文下降：64K 为 86.9%、128K 83.7%、512K **79.8%** —— 这是 512K 解码
掉到 16 tok/s 的主因（每轮约五分之一的 KV 要从锁页内存取）。

生成期间的实时占用（32K 档，`nvidia-smi` + `/proc/stat` 每秒采样，500 token 一次请求）：

| 样本 | CPU 忙 | GPU 利用率 | 显存 |
| --- | ---: | ---: | ---: |
| 1–7（生成中） | 87–97% | 88–95% | 6754 MiB |
| 8（收尾） | 63% | 0% | 6754 MiB |

**CPU 和 GPU 是同时吃满的**，这是 8 GB 显存的必然结果：10240 个专家里只有约 1600 个能留在显存，
其余 8540 个（14.6 GB）由 22 个 CPU worker 用 AVX2 现算。日志原文：

```
8540 of 10240 experts are not on it (14.6 GB, a stream floor of 523 ms), 22 pool workers
```

所以每个 token 都是 CPU + GPU 协同产物，任一侧再快也提不上去——这也是本机 60–66 tok/s 的天花板来源。

---

## 8. 与「8 GB / 80 tok/s」那份记录的对比

社区里还有一份公开记录：[wiseaser/qwen4-35b-on-8gb-vram-80toks](https://github.com/wiseaser/qwen4-35b-on-8gb-vram-80toks)，
硬件是 RTX 3060 8 GB、i5-12490F（**同样没有 AVX-512**）、31.8 GiB，用的是
Strata **0.1.74 Windows 原生版**，MTP `--spec 2` + `mtp-rt-iq4nl`、`--expert-cache auto`（2014 槽）、
`--kv int8 --kv-grow`、128K 档、**不启用视觉**、专用推理机（空闲显存仅 150–180 MiB）。
报告的解码是 68.9–87.1 tok/s，预填充 1483 tok/s。

看起来同样的卡、同样的量化，为什么差一倍？在本机逐项复现后，结论如下（全部为实测，不是推算）：

| 假设 | 结论 | 证据 |
| --- | --- | --- |
| 内存不够，专家没全装进 RAM | **否定** | 显存外的专家总共只有 13.55 GiB，14.5 GiB 预算早已全覆盖（日志 `RAM budget 14.50 GiB: 8540 of the 13.55 GiB of experts`）。把 WSL 内存从 22 GB 提到 27 GB，解码反而降到 36 |
| 专家缓存槽位不够 | **成立，且是主因** | 128K 档 1000 → 1500 槽：40.7 → **58.6 tok/s**（+44%），命中率 56% → 65% |
| 走 arena 模式（去掉 `--expert-profile`，让 `--kv-grow` 生效） | **本机不可行** | 引擎加载 16.25 GiB 的 expert arena 后显存只剩 2.19 GiB，`cudaMalloc(2.06 GiB) failed`。对方能开 2014 槽，靠的是 0.1.74 更低的显存底噪 |
| `--expert-cache auto` | **0.1.74 才有的语法** | 0.1.73 只接受数字，传 `auto` 会以 exit 2 打印用法 |

真正卡住的是**视觉与大缓存在 8 GB 上互斥**（128K 档实测）：

| 配置 | 解码 | 显存余量 |
| --- | ---: | ---: |
| 视觉常驻 + 1000 槽（本仓库默认） | 40.7 | 1519 MiB |
| **关视觉 + 1500 槽** | **58.6** | 709 MiB |
| 视觉常驻 + 1500 槽 | 31.1 | 707 MiB |
| `vision.elastic: true` + 1500 槽 | 43.9 | 1603 MiB |

最后一行值得说明：弹性视觉（编码器按需启动、空闲 120 秒卸载）确实能同时保住图像能力，
但引擎为了给它留显存，**会自动把缓存从 1500 砍到 948 槽**，所以收益有限。

**因此那份记录的 68.9 tok/s 以「不启用视觉」为前提。** 本仓库选择保留视觉，
对应上限约为 32K 档 50–60 / 64K 档 37–55 / 128K 档 44 / 262K 档 36 / 512K 档 17 tok/s；放弃视觉则 128K 档可到约 58–59。
要在保留图像能力的前提下真正超过 70，需要更大的显存。

> 顺带一条来自那份记录的更正：`--max-context` 超过 262144 时的警告，来自 GGUF 里的一个陈旧 key
> （模型实际 `max_position_embeddings = 1048576`），可以安全忽略。

---

## 9. 踩过的坑

| # | 现象 | 原因 | 解决 |
| --- | --- | --- | --- |
| 1 | `unknown argument: serve` | `serve` 不是子命令 | 正确写法是 `strata --serve ...` |
| 2 | `the pack's shape is not the Flash-Next drafter` | 0.1.75.1 硬编码 Flash-Next 形状，无 Qwen4 补丁 | 自编 0.1.73 + 4 个补丁 |
| 3 | 草稿层被静默丢弃，解码腰斩 | `short of GPU memory: ... 3.92 GiB`，8 GB 卡放不下 MTP Q8（1.87 GiB） | 换 DFlash2（242 MiB）；或接受无草稿 |
| 4 | 引擎 exit 2，日志 `needs --native SHARD1, --spec T (T>=2) and --prefill CHUNK` | native(IQ) pack 必须同时给 `--spec` 与 `--prefill`；服务端只在 dflash2 路径自动注入 `--spec` | profile 里显式写 `--spec 6` |
| 5 | `--resident-cpu-experts requires --mmap-experts and a static --expert-profile` | 给了常驻预算却没给热度表，引擎走了另一条路径 | 补 `--expert-profile` |
| 6 | `FileNotFoundError: .../runtime/xxx.log` | server.py 不会创建日志目录 | 启动前 `mkdir -p $MODEL_ROOT/runtime` |
| 7 | 显存被白占、专家缓存变小 | 512K 档 KV 分流占 5.16 GiB 锁页内存，短对话也照占 | 缩短上下文（32K 档 KV 全进显存） |
| 8 | `--kv-grow` 看着加了但没生效 | 单卡 + profile 场景引擎主动关闭（日志有明说） | 靠 `--kv-resident` 手动分流 |
| 9 | Windows 上 `ln -sfn` 建软链不可靠 | 需管理员或退化为复制 10 GB | profile 的 `--ple-gguf` 直指 shard2 原件 |
| 10 | `objdump` 见 166 个函数含 zmm，担心 SIGILL | AVX-512 内核由 CPUID 派发，源码里本来就有 | 实跑验证不崩即可；`cuobjdump` 确认 sm_120 cubin 才是关键 |
| 11 | `.wslconfig` 报"未知的键" | WSL 3.x 改了键位置 | `autoMemoryReclaim`/`sparseVhd` 移到 `[experimental]` |
| 12 | mmproj 有、模型却不认图 | 缺读图器，且引擎参数缺 `--vision` | 编 `terminal/tools/vision/own`，profile 加 `vision` 段 + `--vision` |
| 13 | 图片请求变慢 | 图片走非 layer-major 预填充（日志 `layer-major off ... an image prompt`） | 设计如此，接受 |
| 14 | `content` 为空字符串 | 短 `max_tokens` 被 `reasoning_content` 吃光 | `max_tokens ≥ 200`，或渲染 reasoning 字段 |
| 15 | 删了 30 GB，磁盘可用没变 | 删除被安全删除钩子接管，文件进了回收站（`rm` 和 `Remove-Item` 都中招） | 清 `$RECYCLE.BIN` 里本项目的条目，勿整体清空 |
| 16 | 预热阶段速度忽高忽低 | 页缓存 + 自适应层级初始状态 | 每个变体跑两轮，只取第二轮；跨会话不可直接比 |
| 17 | 任务管理器里 GPU 占用一直是 0%，只看到 CPU 100% | CUDA 计算不计入"3D"引擎的统计；引擎又跑在 WSL 里，Windows 进程列表里根本看不到 `strata` | 用 `nvidia-smi` 看。实测生成期间 GPU 88–95%、CPU 87–97%，**不是显卡闲着** |
| 18 | 64K 档直接沿用 32K 参数会 OOM | 64K 的 KV 约 720 MB，32K 在 1600 槽时只剩 569 MiB 余量 | 加 `--kv-resident 20480`，让 KV 溢出到锁页内存，显存占用与 32K 持平 |
| 19 | 0.1.76 起 `--draft dflash2` 启动即退出 | 新引擎要求草稿词表 | 加 `--mtp-draft-vocab <strata>/terminal/data/draft_vocab.bin` |
| 20 | 同一套参数换引擎后变慢 | `--spec` 最优窗口与 `k8v4` 是否划算都随引擎/档位反转 | 0.1.76：spec 4 最快；k8v4 只在 512K 划算 |
| 21 | 同一配置两次测出 52 和 80 | 262K/512K 档波动 ±25%，单次 A/B 会把噪声当优化 | 交替「无开关 / 有开关」各 4 次，比中位数；单次差异小于 20% 一律不认 |

---

## 10. 已知限制

- **8 GB 显存放不下两套**：五档互斥，切换要重启 + 1–3 分钟加载
- **32K 档加载后仅剩 405 MiB 显存**：再开 GPU 版视觉（约 1.1 GB）会 OOM
- **更高精度量化不可行**：`Q5_K_XL`（约 24 GB）/`Q6_K_XL`（约 27 GB）超出 21 GB 的 WSL 内存
- **不支持 docx/pdf 直读**：接口只接受文本与图片，需先转 Markdown，或把页面渲染成图片走视觉
- **视觉走 CPU**：编码占用 12 线程，那几秒内解码会略降

---

## 11. 依赖与致谢

- 引擎：[saatvik-viniak/Strata](https://github.com/saatvik-viniak/Strata)（固定提交 `18d4670`）
- 补丁与运行配方：[Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop](https://github.com/Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop)
- 模型权重：[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)、DFlash2 草稿器来自 `RadixArk/Qwen4-35B-A3B-Dflash2`

补丁文件与专家热度表来自上述参考仓库，本仓库不复制它们，只记录使用方式。模型权重遵循其原始许可。

---

## 12. 隐私说明

本仓库**不含**任何 API 密钥、端口口令、账户信息或本机绝对路径：

- 密钥一律通过 `STRATA_API_KEY` 环境变量传入，脚本中无默认值
- 路径一律使用 `$HOME` 或 `/path/to` 占位
- 生成的 `profiles/run-*.json` 含绝对路径，已加入 `.gitignore`
