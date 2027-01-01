# Qwen4-35B-A3B on RTX 5070 Laptop (8 GB VRAM)

在 **8 GB 显存**的笔记本上把 **Qwen4-35B-A3B**（MoE，总参数 35B、激活 3B）跑到 **32K 档 136 tok/s**
（短对话；灌满 2.5 万 token 上下文时 102 tok/s），带 **DFlash2 草稿加速**、**最长 1M 上下文（99.8 万 token 实测）**和**视觉读图**。

引擎是 [Strata](https://github.com/saatvik-viniak/Strata)，官方 0.1.100 Linux CUDA 13 包，无需编译。
参考配置来自 [Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop](https://github.com/Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop)，
本仓库记录的是在**另一套硬件**（Blackwell sm_120 + 无 AVX-512 的 CPU）上重新走通的过程与实测差异。

> **每个参数为什么是这个值、什么已经试过不行、改之前必须知道什么，都在 [AGENTS.md](AGENTS.md)。**
> 这份 README 只讲结论和操作。

---

## 1. 成果

| 档位 | 上下文 | 短对话解码 | 近满上下文（prompt → 解码） | 定位 |
| --- | ---: | ---: | ---: | --- |
| 32K | 32,768 | **133–138（中位 136）** | 2.57 万 → **102** | 日常问答、写代码 |
| 64K | 65,536 | **127–135（中位 130）** | 5.14 万 → 81–115 | 3–5 万字文档 |
| 128K | 131,072 | **127–135（中位 130）** | 10.3 万 → 70–77 | 中型仓库、整本长文档 |
| 262K | 262,144 | 120 | 18.8 万 → **90–97** | 长篇技术文档、检索 |
| 512K | 524,288 | 118（流式 KV） | 47.9 万 → **54–63** | 超大材料一次塞入 |
| 1M | 1,048,576 | 26–64（中位 53） | 99.8 万 → **41** | 整本资料库、跨仓库审计 |

> 短对话 = 5 个不同主题的 7.5K prompt、200 token 输出，同一服务连发；近满上下文 = 灌到约 44–79% 上限的
> 真实材料、同样生成约 120 token，检索全中（前五档各 5/5，1M 档 10/10）。
> 262K 与 512K（流式 KV）的近满行是 2026-12-30 在 0.1.97 上复测的，512K 为 10 针 10/10（见 AGENTS §4.23）；
> 2026-12-31 的 0.1.99 六档冒烟与 262K 冷启 ABBA 与 0.1.97 持平（decode 112.0 对 113.4、9.9K 预填充 ~2290 对 ~2340，均在噪声内，见 §4.24），
> 六档槽位与 0.1.97 相差 ≤2（512K 1559、1M 1107）。
> 2027-01-01 的 0.1.100：262K 短对话 ABBA decode **+4%**（125.0 对 120.1）、9.9K 预填充持平（2361 对 2390），槽 1797 对 1800；
> 97K 长 prompt ABBA 在钉回 `--kv-grow` 后与 0.1.99 持平（见 AGENTS §4.26）。
> 32K/64K/128K 有多轮样本（64K 与 128K 各三轮交替），262K/512K 的短对话是单轮；近满上下文每档至少一轮，64K/128K 各两轮。
> 这一列明显低于左列不是退步，是长上下文把专家命中率从 71% 压到 42–46%（262K/512K）。
> **64K 与 128K 是同一档速度**：2026-12-10 交替三轮、每档 15 个样本，干净两轮 10 值中位 129.5 对 130.5，差 0.8%。
> 两档 profile 只差 `--max-context`，`--kv-grow` 弹性 KV 起 16384 cells，7.5K prompt 的实际 KV 完全相同；
> 专家槽 1584 对 1523（−3.9%）也没落在命中率上（63.9–73.4% 对 64.4–73.2%）。
> 早先写过的 64K `112–122` 是同配置的整档低点，不是 128K 的优势——**选 128K 不吃速度损失**。
> 这台机器**同配置单次测量波动 ±25%**：64K 两次 81 与 115、128K 两次 77 与 70 就是同一配置。
> 比较两个方案必须交替跑多轮取中位，单次结果没有判断力。
>
> **1M 档不是前五档的线性延长，它换了一套 KV 布局。** KV 总量 5.63 GiB（`--kv q4_0`），8 GB 显存装不下，
> 所以改用 `--kv-resident 20480`：整份 KV 锁在内存里、每层 20480 cells 常驻显存（实测解码时
> 90.1% 的 KV 块命中显存，只有 536 MiB 走内存）。同时必须开 `--rope-scaling yarn --rope-scale 4`，
> 因为模型训练上下文只有 262,144。代价是短对话也慢一半：7.5K prompt 预填充 540–901 tok/s、解码 26–64，
> 前五档同口径是 2,000 tok/s / 130。换来的是 **99.77 万 token 一次读完**：预填充 868 tok/s、
> 19 分钟出第一个字、解码仍有 41 tok/s、10 针检索 10/10。
>
> **512K 档 2026-12-25 起改用流式 KV（`--kv-resident 20480`）**：k8v4 KV 整份 3.98 GiB 锁在内存、每层 20480 cells
> 常驻显存，取代原来的 `--kv-grow`。48.3 万 token 实测通过（预填充 1,792 tok/s、TTFT 269.6 s、解码 61.2 tok/s），
> 短对话解码 118、加载 1269 槽 / 空闲 609 MiB。旧的弹性 KV 在 48.3 万报 `the K/V cannot grow ... no VRAM is left`
> （上限约 30 万），已弃用。代价：锁页 KV 与专家 arena 共享锁页额度，512K 档把 `STRATA_ARENA_PIN_GIB` 从 14 降到 10
> （14 会启动失败：arena 只锁到 12.77 GiB 就被驱动拒绝、expert cache 0 槽）；灌到 48 万时 WSL 已用 25.9 / 26 GB、
> Windows 只剩约 0.4 GB，接近上限时不要同时开重内存程序（见 AGENTS §4.22）。

其他能力：

- **视觉读图**：默认 CPU 读图器，不占显存，整次请求约 4.7 s；0.1.99 起可选 elastic GPU 读图
  （profile `vision.gpu: true`）：首图约 19 s（含 14 s 预热），之后约 1 s，编码完立即归还显存（空闲 0 MiB）
- **DFlash2 草稿器**：占用 232 MiB 显存，草稿接受率 69–92%（近期八次实测，越短的回答越容易接受）
- **OpenAI / Anthropic 兼容接口**：`/v1/chat/completions`、`/v1/messages`

---

## 2. 硬件与环境

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA RTX 5070 Laptop, 8 GB, **compute capability 12.0 (sm_120)** |
| CPU | 异构 24 线程（8 P-core + 16 E-core），**无 AVX-512** |
| 内存 | 31.4 GB |
| 系统 | Windows 11 + WSL2 (Ubuntu 24.04) |
| 驱动 / CUDA | 621.24 / 13.2（WSL 专用源） |
| 引擎 | Strata **0.1.100**（官方 Linux CUDA 13 包，`archs 75;86;89;90;120`） |

模型：`unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-IQ4_XS`（约 30.6 GiB，两分片）。

---

## 3. 六档怎么选

**主力仍是 32K**，但 2026-12-10 起五档的差距比过去小得多：
引擎走"全池热晋"（16.25 GiB 全专家常驻内存 + 弹性 KV + PCIe 异构分担）后，
512K 从 37.7 拉到 104.9 tok/s，262K 从 106.8 到 119.9，不再有"长档必然腰斩"的现象。

前五档只差这几个参数；1M 档换 KV 布局，单独两行：

| 参数 | 32K | 64K | 128K | 262K | 512K | 1M | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `--max-context` | 32768 | 65536 | 131072 | 262144 | 524288 | 1048576 | 输入+输出合计上限 |
| `--kv` | k8v4 | k8v4 | k8v4 | k8v4 | k8v4 | **q4_0** | 1M 的 KV 5.63 GiB，只有 q4_0 装得下 |
| `--expert-cache` | auto | auto | auto | auto | auto | auto | 引擎按剩余显存自定（680–1613 槽） |
| `--spec` / `--draft-conf` | 自动 | 自动 | 自动 | 自动 | 自动 | 自动 | 由 Control 0.1.100 按草稿器注入（本卡 spec 6 / conf 0.35），不写进 profile `args`（写了会被覆盖）；要改只能写 profile 顶层 `user_args`，0.1.97/0.1.99 实测 4 / 8 / 0.55 都不优于默认（AGENTS §4.23） |
| `--lookup-chain` | **4** | 不设 | 不设 | 不设 | 不设 | 不设 | 32K 加查表链，见 4.9 |
| `--conversation-cache-mib` | 2048 | 1024 | 1024 | 1024 | 1024 | 1024 | 六档显式定值，见 4.10 |
| `--kv-resident` | —（`user_args` 钉 0） | — | —（`user_args` 钉 0） | —（`user_args` 钉 0） | **20480** | **20480** | 512K/1M：整份 KV 锁内存、每层 20480 cells 常驻显存（替代 `--kv-grow`）；512K 的 k8v4 KV 3.98 GiB、1M 的 q4_0 5.63 GiB。**0.1.100 的 Control 会在 8 GB 卡 ctx≥128K 自动加 `--kv-resident 20480` 并关掉 `--kv-grow`**（+1.99 GiB 锁页 RAM、97K 长 prompt decode −20%），所以 128K/262K 用 `user_args` 钉 `--kv-resident 0` 保持 `--kv-grow`，1M 钉 20480（见 AGENTS §4.26） |
| `STRATA_ARENA_PIN_GIB` | 14 | 14 | 14 | 14 | **10** | 14 | 512K 档降为 10：3.98 GiB 锁页 KV + 10 GiB arena = 13.98 GiB 锁页总额，14 会顶爆（见 4.22） |
| `--rope-scaling` / `--rope-scale` | — | — | — | — | — | **yarn / 4** | 仅 1M：训练上下文 262,144，1M 是它的 4 倍 |
| `STRATA_QSA_K8V4_TC` | 1 | 1 | 1 | 1 | 1 | — | 只对 k8v4 生效；1M 用 q4_0，这条开关不起作用 |
| `STRATA_PF_MXFP8` / `STRATA_PF_OWN_CHUNK` | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 0.1.81 的 Blackwell MXFP8 预填充路径：9.9K prompt 预填充 +8~9%，decode 不变 |
| `STRATA_PREFILL_WARM` | 0 | 0 | 0 | 0 | 0 | 0 | 跳过启动时 26–70 s 的 GEMM 预热；代价是前两次预填充各 +3~5 s |

> 每个值的实测依据见 [AGENTS.md 第 4 节](AGENTS.md)。
> **不要加 `--resident-budget-gib`**；除 512K/1M 档外**也不要加 `--kv-resident`**：两者只要出现任意一个，
> 引擎就退回"部分专家补集 + 其余读盘"模式，并静默关闭 `--kv-grow`
> （日志 `--kv-grow is off`）。实测五档 decode 因此差 9%–178%，详见 AGENTS §4.12。512K/1M 档用的是 `--kv-resident`，
> 但同样**不要**再加 `--resident-budget-gib`，否则专家退回按需读盘。

其余共有：`--prefill 2048`、`--vram-reserve-mib 544`、`--ram-keep-gib 2`（前四档用 `--kv-grow`，512K/1M 用 `--kv-resident`）、
`--adapt-every 12 --adapt-swaps 64 --adapt-decay 0.90`、`--vision`、DFlash2 selector 包与 `--mtp-draft-vocab`；
`STRATA_PREFILL_LM_TOKENS=6144`（与 `--prefill 2048` 三倍咬合，见 AGENTS §4.8）。
32K–262K 四档另加环境变量 `STRATA_POOL_CORES=8-23`。

> **不要设 `STRATA_NO_ARENA_THP=1`**：它会让 16.25 GiB 专家 arena 退回 4 KB 页
> （`AnonHugePages` 0 kB → 4.2M 个页），实测慢 2–9%、幅度在本机噪声内，但机制明确、零成本，
> 见 AGENTS §4.13。

---

## 4. 部署

### 0. 前置

- Windows 11，BIOS/系统已启用虚拟化；WSL2 可用（`wsl --install --no-distribution` 后重启）
- 磁盘：WSL 虚拟磁盘约 49 GB（模型 33 + 引擎与源码 2.7 + CUDA 与系统）

WSL 内存配置（`%USERPROFILE%\.wslconfig`）：

```ini
[wsl2]
memory=26GB
processors=24
swap=8GB
swapFile=<DRIVE>:\\WSL\\swap.vhdx

[experimental]
autoMemoryReclaim=disabled
sparseVhd=true
```

进入 WSL 后再做一步（长会话 agent 必需，2026-12-31 实测，见 AGENTS §4.25）：

```bash
printf 'vm.swappiness=10\n' > /etc/sysctl.d/99-qwen4-memory.conf
```

默认 `swappiness=60` 时，26 GB 预算被 100K token 会话 + 会话缓存快照顶满后内核会把引擎的堆（~3.75 GB）
换进 swap，同时留着几 GB 的 PLE 页缓存；预填充随之从 ~2,000 掉到 12–146 tok/s。改成 10 后 `wsl --shutdown`
重进生效（`cat /proc/sys/vm/swappiness` 应为 10），压力下优先丢页缓存。

> WSL 3.x 不识别 `[wsl2]` 段里的 `autoMemoryReclaim` / `sparseVhd`，要放到 `[experimental]`。
> `autoMemoryReclaim` 必须关掉——否则专家内存池的页缓存会被当闲置内存回收，每轮换入都要重读磁盘。
>
> **`memory` 至少给 26 GB**（31–32 GB 物理内存的机器）。钱花在三处：
>
> 1. **专家 arena 16.25 GiB**——anon + THP，加载后固定不动，回收不了；
> 2. **PLE 表 11 GB**（`UD-IQ4_XS` 的 `-00002-of-00002.gguf`）——`--ple-io mmap` 下走页缓存，
>    可回收，但热行必须常驻：PLE 每个 token、每一层都查一次表。改成 `--ple-io direct`
>    （引擎默认，整张表不进内存）实测 **decode 121.0 → 104.7，掉 12%**，而预填充一字不差
>    （32K、5 主题 7.5K prompt、ABBA 两轮，两对同位置方向一致）。所以这 11 GB 里有一部分是省不掉的；
> 3. **弹性 KV**——512K 档满上下文 3.98 GiB（32K 只有 0.27 GiB）。
>
> 专家 arena 16.25 GiB 加 512K 的 KV 3.98 GiB 是 20.2 GiB，32K 档还要留出会话缓存所需的 196 MiB + 2560 MiB floor，余下不到 3 GB
> 给 PLE 的热页和运行时缓冲——这就是 26 GB 这个数字的来历。实测 22 GB 时 32K 只能二选一
> （日志 `skip parking`），24 GB 仍差 44–70 MiB，26 GB 才两全（`parked 7761 tokens in 82.1 ms`、
> 切回 TTFT 0.36 s）。`memory` 只是上限，vmmem 按需增长到 20–22 GB 就停，不会立刻占满。
>
> 想降到 24 GB 只有两条路：砍 PLE 页缓存（decode 掉 12%）或砍专家 arena（不再全池热晋，
> 512K 从 105 掉回 37.7）。两条都比多给 2 GB 贵。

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

### 3. 装引擎

```bash
# Linux x86_64 CUDA 13 包（约 734 MB；必须是 q4_lite 形状，见下）
curl -L -o q4lite.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.48/strata-q4-lite-0.1.100-linux-x86_64-cuda-cuda13.tar.gz
mkdir -p ~/qwen4-engine/0.1.100 && tar xzf q4lite.tar.gz -C ~/qwen4-engine/0.1.100
~/qwen4-engine/0.1.100/strata --version      # 应输出 strata 0.1.100
```

装完建议 `sha256sum` 对一遍 release 里的 `SHA256SUMS.txt`（或 `v0.2.48/strata-feed.json` 的 `shape_engines`，
`q4_lite` 在 linux-x86_64/cuda13 上最新是 0.1.100；本包 734,287,111 B，sha256 `ae802437…a2dcea`）。
包里自带 `libcublas.so.13` 等依赖。
**别下 `strata-engine-...tar.gz` 主 `strata` 包**：它的编译期几何不是 q4_lite，Qwen4-35B-A3B 用 IQ4_XS pack
启动会直接报 `native experts: expert geometry is not whole blocks`（0.1.81–0.1.84 实测；0.2.39 的
`strata-engine-0.1.91` 未测，别拿它替 q4-lite）。认准资产名里的 `strata-q4-lite-`。
**DFlash2 需要 `--mtp-draft-vocab`**，用包里自带的 `terminal/data/draft_vocab.bin` 即可。

**0.1.89 起（0.1.100 同样）在 WSL2 上必须 `STRATA_KV_AUTO_RESIDENT=0`**（默认 auto KV-spill 的
`cudaHostRegister` 锁页失败；0.1.100 仍会回退到 eager full host pin 才起得来，上游 issue #10942 仍 open）；生成的 profile 已内置。
另 `--vram-reserve-mib` 用 544 而不是 512，否则 262K 预填充超级块会从 6144 掉到 4096（−20%）。
**0.1.100 起 Control 的启动 VRAM 计划会在 8 GB 卡 ctx≥128K 自动加 `--kv-resident 20480`**：
第一次升级后先看 stdout 有没有 `short of GPU memory ... (KV window 20480 tokens in VRAM, ...)`；生成的 profile 用
`user_args` 钉 `--kv-resident 0`（128K/262K）或 20480（1M）就能压住，细节与数据见 AGENTS §4.20 / §4.21 / §4.23–§4.26。

旧版目录可以留着，`STRATA_ENGINE=$HOME/qwen4-engine/0.1.99/strata`（并把 profile 的 `exe`/`vision.exe` 指回 0.1.99）
就能一键回滚。

**serve 层（Control，与引擎分开）**：

```bash
# v0.2.48 的官方预打包（约 97 MB），自带 Python 3.12 与依赖
curl -L -o control.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.48/strata-control-0.1.100-linux-x86_64.tar.gz
mkdir -p ~/qwen4-control/0.1.100 && tar xzf control.tar.gz -C ~/qwen4-control/0.1.100
~/qwen4-control/0.1.100/bin/strata --version     # 应输出 strata 0.2.48 (build 0.1.100; ...)
```

`serve-tier.sh` 默认用 `$HOME/qwen4-control/0.1.100`（`STRATA_CONTROL_ROOT` 可覆盖）；没有这个目录时会回落到
`$STRATA_ROOT/terminal/serve/server.py`（旧源码 checkout）。

### 4. 下载模型

```bash
# 约 30.6 GiB，国内建议 ModelScope
#   weights/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf
#   weights/RadixArk/model.safetensors + config.json      (DFlash2 草稿器)
#   mmproj-BF16.gguf                                      (视觉投影器)
```

### 5. 生成运行包

```bash
export STRATA_ROOT=$HOME/qwen4-strata
export MODEL_ROOT=$HOME/qwen4-models
bash scripts/prepare-models.sh /path/to/downloads
```

产出：`trunk-iq4-xs-40.gguf`（19 GB，**专家字节在这里**）、`pack-iq4-xs-40/`（783 MB，索引 + dense）、
`dflash2-selector-q4.pack`、两份专家热度表。

### 6. 视觉（可选）

```bash
bash scripts/setup-vision.sh /path/to/downloads/mmproj-BF16.gguf
```

自检输出应为 `READY 2048 own`。

### 7. 生成配置并启动

```bash
python3 profiles/gen-profiles.py
export STRATA_API_KEY=$(openssl rand -hex 16)
bash scripts/serve-tier.sh 32k
```

Windows 侧双击 `scripts\start-32k.cmd` 亦可（需先 `set STRATA_API_KEY=...`，
并设置 `REPO_IN_WSL` 指向 WSL 内仓库路径）。

---

## 5. 实测数据

- **PCIe**：主机→显存 26.4 GB/s（PCIe 5.0 x8；引擎每次探测落在 26–29 GB/s，`--pcie-frac` 按实测自适应）
- **CPU 专家内核**：引擎自报 `AVX-2`（无 AVX-512 时自动降级）
- **KV 弹性**：前五档都从 16384 cells 起步（32K 0.16/0.27 GiB、512K 0.16/3.98 GiB），随上下文增长从专家槽下方借显存。
  512K 灌到 22.9 万 token 时涨到 229376 cells（1.76 GiB），借走 616 个槽，仍留 546 槽存专家。
  1M 档不用弹性：KV 5.63 GiB 全锁在内存、每层 20480 cells 常驻显存，解码时 90.1% 的 KV 块命中显存
  （1,350,520 次块读里只有 536.3 MiB 走内存）
- **引擎启动**：30–70 秒（读 19 GB 主干 + 铺 16.25 GiB 专家进内存；页缓存热时 34 s，冷读 69 s，两次实测）

长上下文实测（灌入接近上限的真实 prompt）：

| 档 | prompt | 预填充 | TTFT | 解码 | 检索 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 25,709 | **2304 tok/s** | 11.2 s | 101.7 tok/s | 5/5 |
| 64K | 51,434 | **2406–2442 tok/s** | 21.1–21.4 s | 81–115 tok/s | 5/5 |
| 128K | 102,884 | **2410–2416 tok/s** | 42.6–42.7 s | 70–77 tok/s | 5/5 |
| 262K | 187,935 | **2510 tok/s** | 74.9 s | 96.5 tok/s | 5/5 |
| 512K | 228,534 | **1971 tok/s** | 116.0 s | 90.4 tok/s | 5/5 |
| 512K（流式 KV，近上限） | 479,061 | **1683 tok/s**（0.1.94 1875） | 284.7 s（0.1.94 255.5） | **54–63 tok/s**（0.1.94 59–70） | **10/10**（0.1.97 与 0.1.94 四臂答案逐字相同） |
| 512K（旧弹性 KV，上限附近） | 299,300 | 1,867 tok/s | 160.3 s | 70.1 tok/s | 10/10 |
| **1M** | **997,760** | 868 tok/s | **1150.2 s** | **41.3 tok/s** | **10/10** |

加载完成时的专家槽：32K 1613、64K 1584、128K 1523、262K 1403、512K 1162、1M 867；前五档空闲显存几乎一样
（777–781 MiB，`auto` 会把显存铺到同一个目标）。真正的差别在长 prompt：512K 灌到 22.9 万 token 时
KV 借走 616 槽、free 掉到 105 MiB，引擎随即关掉 layer-major 预填充路径。

**两个容量墙，都在显存侧、不在模型侧**：
- 旧 512K 档（`--kv-grow`）灌到 483,328 token 时报 `the K/V cannot grow to this prompt: no VRAM is left`，29.9 万时正常；
  2026-12-25 起改流式 `--kv-resident 20480` 后 483,161 token 通过（预填充 1792 tok/s、解码 61.2、KV 80.4% 块读命中显存），
  代价是 `STRATA_ARENA_PIN_GIB` 需降到 10、近上限时内存只剩 ~0.4 GB（AGENTS §4.22）。
  0.1.97 上复测：473,721 token 通过（预填充 1555.5 tok/s、TTFT 305.3 s）；0.1.97 对 0.1.94 同轮 ABBA 短对话
  decode 106.3/101.4 对 111.4/115.5（约 −7%）、首个 9.9K 预填充持平（AGENTS §4.23）。
- 1M 档若沿用前五档的 `k8v4 + --kv-grow`，虽然能启动，但 `--max-context 1M` 会在启动时预占约 1.5 GiB
  （约为 KV 总量的 19%），专家槽从 1403 掉到 680；实测 19.8 万 token 正常、40.1 万报
  `the K/V cannot grow to this prompt: no VRAM is left`——**比 262K 档还能装的更少**。
  换成 q4_0 + 流式之后才真正到 99.8 万。

**解码那一列要看清口径**：它是"刚预填充完、生成前约 120 token"的速率。同档换成连续写满长回答会低一截：
32K 写 600 token 是 109.5（对 136）、262K 写 900 token 是 73.8（对 87.1，且 prompt 已到 22.6 万）。
原因是生成越长，路由越往缓存外的专家上跑，`--adapt-every 12` 跟着换也追不回来。
所以对比要分四个口径：短答解码（§1 左列）、近满上下文解码（§1 右列）、长回答（本节）、端到端（含预填充）。

比"长回答变慢"更要紧的是**上下文本身**：262K 灌到 18.7 万 token 时专家命中率只有 45.5%，
而 7.5K 短对话有 71%。全池常驻把"未命中"的成本从读盘（1.5 GB/s）换成读内存（10 GB/s 级），
所以长上下文不再腰斩（512K 从 58 到 90），但命中率这一层仍然是结构性的。

预填充比解码稳定得多：同一配置多轮落在 1971–2442 tok/s 之间（±11%），而解码能差 40%（64K 的 81 与 115）。

**GPU 先满，CPU 跟着忙**（32K 档写 600 token 时采样：GPU 峰值 99%、均值 82%；CPU 27–71%、均值 64%，
采样间隔 1 s）。这是 8 GB 显存的必然结果：10240 个专家里只有 1162–1613 个留在显存，
其余 8600 多个由 16 个 E 核 pool worker 现算——它们的权重在内存池里（`loaded 16.25 GiB`），不再读盘，
这是"全池热晋"带来最大跨度的原因。GPU 侧一慢，CPU 就空等；反过来 CPU 也堵不住 GPU，
所以两侧都还有余量时速度也不会涨。

---

## 6. 几个关键取舍

1. **放弃 MTP，用 DFlash2。** MTP Q8 要 1.87 GiB，8 GB 卡放不下（草稿层被静默丢弃）；
   MTP Q2 装得下但接受率 20.7%、解码从 21.4 掉到 9.1。DFlash2 只要 232 MiB。
   参考机是 AVX-512 所以 MTP 是正收益——**同一套参数换硬件，结论会反过来**。

2. **视觉不再是取舍。** 2026-12-10 实测：128K 档加不加 `--vision` 都是 **1523 槽**、空闲显存也相同
   （日志 `strata-vision: own tower ... on the CPU, 12 threads`）。旧版"视觉常驻 vs 大缓存"的互斥
   （1000 槽 / 40.7 tok/s）是当时引擎给视觉预留显存造成的，`--expert-cache auto` 之后不再成立。
   代价只剩读图那几秒占 12 个 CPU 线程、解码略降。

3. **每换一次引擎，`--spec` 和 `--kv` 都要重测。** 历史上 `--spec` 三次测量三种排序
   （0.1.73→2、0.1.76→4、0.1.77→6）。0.1.97 + Control 0.1.98 上发现这两项早就不由 profile 的
   `args` 管了：Control 的 `drafting.apply` 按草稿器注入 `--spec 6 --draft-conf 0.35`，
   只有 profile 顶层 `"user_args"` 里的值才生效；用 `user_args` 实测（262K，每臂 2 次冷启交替）
   spec4 114.1、spec8 118.6、draft-conf 0.55 113.0 对默认 118.6 → 保持默认 6 / 0.35，六档都不 pin。
   `--kv` 仍由 args 生效：q4_0 解码无稳定收益、预填充低 10–15%，fp8 预填充低 20%，
   k8v4 保持（0.1.79 起 `STRATA_QSA_K8V4_TC=1` 只对 k8v4 生效）。详见 AGENTS §4.23。

4. **不加任何未验证的上游开关。** 试过 #8693、#8684，收益要么来自各自主张不到的基座，
   要么落在这台机器的噪声带里。0.1.77 与 0.1.76 的 1081 个 `STRATA_*` 开关名完全一致，
   0.1.79 是 1094 → 1113，0.1.81 新增 134 个。真正采纳的只有 `STRATA_QSA_K8V4_TC=1`
   （预填充 +6~8%，0.1.79）和 0.1.81 的 `STRATA_PF_MXFP8=1` + `STRATA_PF_OWN_CHUNK=1`
   （9.9K token 预填充中位 ~2080 → ~2260 tok/s）及 `STRATA_PREFILL_WARM=0`（启动省 16–30 s）。
   0.1.81 另外两个未采纳：`STRATA_SM120_UNMEASURED=1`（单流 decode/prefill 均无收益）、
   `STRATA_PCIE_FAST_LINK=1`（把 `pcie_frac` 拉到 1.00，decode 112 → 78 tok/s）。
   0.1.83（0.2.33）与 0.1.81 实测持平（交替两轮 decode 中位 106.4/122.9 对 119.6/105.0，
   9.9K 预填充中位 2243/2446 对 2496/2369），新增开关全是 RTX 30 / AMD / macOS 专用；
   **按"更新持平或有提升即默认升级"的规则升到 0.1.83**（见 AGENTS §4.17）。
   0.1.84（App 0.2.34；0.2.35/0.2.36 的 NVIDIA Qwen4 未重建，资产仍取 0.2.34）同样实测持平
   （decode 108.5/124.3 对 121.6/118.0，预填充 ~2499 对 ~2204），官方 RTX 5070 上 logits 与 0.2.33
   **逐位相同**；新增 28 个开关全是 KQP_*（AMD/Q2_K/Q3_K）与 `STRATA_REPEATABLE`；按同一规则升到 0.1.84（§4.18）。
   0.1.89（App 0.2.37；0.2.38–0.2.40 无新 q4_lite 包，Control 到 0.1.92）是本轮最大版本：全池溢出/并发、
   per-arch 自动调优、≤16 GB 卡的视觉默认走 CPU、22 个 sm_120 默认开关；WSL 要 `STRATA_KV_AUTO_RESIDENT=0`、
   `--vram-reserve-mib 544` 保住 6144 预填充块。262K 实测 decode 120–129 对 0.1.84 的 120–125（持平），
   9.9K 预填充 2290–2430 对 2475–2550（低 3–7%，噪声内）；按规则升到 0.1.89（§4.20）。
   0.1.94（App 0.2.42；0.2.41 先把 Qwen4 引擎升到 0.1.93，0.2.42 到 0.1.94，Control 0.1.94）：
   262K 冷启 ABBA 实测 **decode 中位 116–121 对 0.1.89 的 84–85（+36–44%）**，预填充健康态持平
   （~2340–2370）；加载后 idle free 613 MiB（0.1.89 605）、槽 1510（对 1502），两轮都保持 2×6144 预填充块。
   0.1.89 在环境多占 ~80 MiB 显存时会掉到 3×4096 且 decode ~84 的悬崖，0.1.94 两轮都没有发生。
   WSL 配置不变（`STRATA_KV_AUTO_RESIDENT=0`、`--vram-reserve-mib 544`），按规则升到 0.1.94（§4.21）。
   0.1.97（腾讯 Hy4.1/NemoChonk 的 0.1.95/0.1.96 之后首个 q4_lite CUDA13 包，来自 v0.2.45；v0.2.46 沿用并
   把 Control 升到 0.1.98）：262K 冷启 ABBA（Control 固定 0.1.98）**decode 中位 128.6 对 0.1.94 的 78.7
   （+63%）**，9.9K 预填充 2280 对 2305（持平）；auto 槽增至 **1747**（2.77 GiB；0.1.94 1510）、idle free 521 MiB
   （0.1.94 613），仍保持 2×6144 预填充块；512K 流式 KV 档也通过（槽 1560 对 1269）。按规则升到 0.1.97（§4.23）。
   0.1.99（v0.2.47，引擎与 Control 同版；本机实测与 0.1.97 持平）：262K 冷启 ABBA decode 112.0 对 113.4（−1%）、
   9.9K 预填充 ~2290 对 ~2340（−2%），槽 1800 对 1802 / free 609–611，仍 2×6144；六档全部启动（512K 1559 槽、
   1M 1107 槽）。发布重点（Blackwell 输出头加速、8 GB 卡的 elastic GPU 视觉、128K–512K 自动 cold-KV SSD spill）
   中，elastic GPU 视觉在本机实测可用：`vision.gpu: true` 时首图 19.4 s（含 14.3 s 预热）、之后同图提问 0.9–1.2 s，
   编码后显存立即归还（0 MiB、experts 恢复 2926/2925 MiB）；CPU 读图同一请求 4.66 s。默认仍用 CPU 读图。
   按规则升到 0.1.99（§4.24）。
   0.1.100（v0.2.48，引擎与 Control 同版）：262K 短对话 ABBA decode **125.0 对 120.1（+4%）**、9.9K 预填充持平
   （2361 对 2390）、槽 1797 对 1800。**但 Control 0.1.100 的 `vram_fit` 会在 8 GB 卡 ctx≥128K 自动注入
   `--kv-resident 20480` 关掉 `--kv-grow`**：262K 的 host 多 1.99 GiB 锁页 KV（长请求后 MemAvailable 只剩
   1.4–2.0 GB）、97K 长 prompt decode −20%（64.8/56.9 对 78.6/76.8）。Profile 用 `user_args` 钉
   `--kv-resident 0`（128K/262K）回到 `--kv-grow`、1M 钉回 20480；钉死后 97K 长 prompt ABBA 与 0.1.99 持平、
   内存同 0.1.99。六档全起（32K 2007、64K 1976、128K 1917、262K 1797、512K 1555、1M 1104 槽）。按规则升到 0.1.100（§4.26）。

5. **参数层面已经拿完。** 相对 0.1.73 时代接近翻倍；再往上只有换更小的量化包（会掉精度）或加内存。

---

## 7. 已知限制

- **8 GB 显存放不下两套**：六档互斥，切换要重启 + 30–70 秒加载
- **512K 档靠流式 KV 才能到 48 万+**：`--kv-resident 20480` + `STRATA_ARENA_PIN_GIB=10`；灌到 48.3 万时 WSL 26 GB 只剩
  ~0.15 GB、Windows 约 0.4 GB，接近上限别同时开重内存程序；更高的上限仍用 1M 档
- **1M 档为容量牺牲速度**：q4_0 KV + 流式，短对话解码 26–64（前五档 130）、预填充 540–901（前五档 2,000）
- **32K 档加载后仅剩约 613–781 MiB 显存**：0.1.99 的 elastic GPU 视觉会临时腾出专家槽再归还（实测可用），
  但默认视觉仍走 CPU：常驻、无首图 16 s 预热；连续读图多时可把 profile 的 `vision.gpu` 设为 `true`
- **更高精度量化不可行**：`Q5_K_XL`（约 24 GB）/`Q6_K_XL`（约 27 GB）超出 26 GB 的 WSL 上限
  （WSL 内实际可用 23 GiB，全池热晋自身已占 20.2 GiB）
- **不支持 docx/pdf 直读**：接口只接受文本与图片
- **视觉默认走 CPU**：编码占用 12 线程，那几秒内解码会略降（整次请求 ~4.7 s）；切 `vision.gpu: true` 后首图 19 s、之后 ~1 s
- **全池热晋把内存吃满**：16.25 GiB 专家常驻 + 弹性 KV，26 GB 是底线；再抬到 27 GB 曾导致系统 OOM
- **262K 长会话 agent 贴着上限**：≥100K token + 带图 + 会话缓存快照（>60K 后 `--conversation-cache-mib 1024`
  装不下、`skip parking`）会把 ~3 GB 堆用起来，26 GB 里只剩不多；务必按 §4 设 `vm.swappiness=10`，
  否则内核把引擎堆换进 swap，预填充会从 ~2,000 塌到 12–146 tok/s，客户端超时重试（AGENTS §4.25）
- **0.1.100 起 Control 会自动开 KV 流式**：8 GB 卡 ctx≥128K 启动时 stdout 多一行 `short of GPU memory ...
  (KV window 20480 tokens in VRAM, the rest read from RAM)` 就说明被注入了 `--kv-resident 20480`；
  本仓库 profile 已用 `user_args` 钉回 `--kv-resident 0` / 20480，自己改 profile 时别把 `user_args` 删掉（AGENTS §4.26）

---

## 8. 最常撞的坑

| 现象 | 原因 | 解决 |
| --- | --- | --- |
| `unknown argument: serve` | `serve` 不是子命令 | 写成 `strata --serve ...` |
| 草稿层被静默丢弃，解码腰斩 | 8 GB 卡放不下 MTP Q8 | 换 DFlash2 |
| 0.1.76 起 `--draft dflash2` 启动即退出 | 新引擎要求草稿词表 | 加 `--mtp-draft-vocab .../draft_vocab.bin` |
| 长档沿用旧参数会腰斩 | 同时给了 `--kv-resident` 与正数 `--resident-budget-gib`，引擎退回"部分专家补集 + 读盘"并静默关闭 `--kv-grow`（512K 只有 37.7 tok/s、262K 命中率 41.9%） | 两者都删，只留 `--kv-grow`；见第 3 节 |
| 0.1.100 上 262K/128K 加载后内存涨 ~1.7 GB、97K 长 prompt decode −20% | Control 0.1.100 的 `vram_fit` 自动加了 `--kv-resident 20480` 并关掉 `--kv-grow`（stdout：`short of GPU memory ... KV window 20480 tokens in VRAM`） | profile 顶层 `"user_args": ["--kv-resident", "0"]`（128K/262K）、`["--kv-resident","20480"]`（1M）；只写在 `args` 里拦不住（AGENTS §4.26） |
| `content` 为空字符串 | 短 `max_tokens` 被 `reasoning_content` 吃光 | `max_tokens ≥ 200` |
| 任务管理器 GPU 占用一直 0% | CUDA 计算不计入"3D"统计，WSL 进程也看不到 | 用 `nvidia-smi` 看 |
| 同一配置两次测出 52 和 80 | 波动 ±25%，单次 A/B 把噪声当优化 | 交替各 4 次比中位 |
| 删了文件磁盘没变 | 安全删除钩子把它送进了回收站 | 清 `$RECYCLE.BIN` 里本项目的条目 |
| 启动到 `almost ready` 后窗口关掉：`pinned-memory-exhausted`，或 `free graphics memory could not be read`，或建不出 stream/预填充缓冲 | 16.25 GiB arena 全量锁页后 Windows 只剩 ~1 GB 空闲，WDDM 预算塌掉，加载期小块 CUDA 分配随机被拒（三种签名同一机制） | 除 512K 外五档 `STRATA_ARENA_PIN_GIB=14`（512K 为 10，见 §4.22）+ 六档 `STRATA_PIN_BY_NEED=1`（只锁最热的 13.6 GiB，decode 无损）；应急仍按 重试 → `drop_caches` → `wsl --shutdown`（见 AGENTS §7.1） |

完整的 28 条见 [AGENTS.md 第 7 节](AGENTS.md)。

---

## 9. 与「8 GB / 80 tok/s」那份记录的对比

社区里有份 [wiseaser/qwen4-35b-on-8gb-vram-80toks](https://github.com/wiseaser/qwen4-35b-on-8gb-vram-80toks)：
RTX 3060 8 GB、i5-12490F（同样无 AVX-512）、31.8 GiB，Strata 0.1.74 Windows 原生版，
MTP `--spec 2`、`--expert-cache auto`（2014 槽）、128K 档、**不启用视觉**、专用推理机。
报告解码 68.9–87.1 tok/s。

逐项复现后，当时把差距归因为"专家缓存槽位"（1000 → 1500 槽、40.7 → 58.6 tok/s）和
"视觉常驻与大缓存互斥"。**2026-12-10 复查后这两个归因都不对**：

- 槽位从来不是可调的瓶颈——现在 `--expert-cache auto` 在 128K 直接给 1523 槽，加不加 `--vision` 都一样；
- 那时真正的限制是"部分常驻池"：给了 `--resident-budget-gib`，引擎只常驻 11.95 GiB 专家，
  剩下 3.2 GiB 每次未命中都读盘。删掉它、让 16.25 GiB 全进内存之后，128K 从 92.5 到 130（+41%）。

所以"68.9 tok/s 以不启用视觉为前提"这条对本机已经失效：现在的 128K 是**开着视觉**的 130 tok/s
（短对话）/ 70–77（近满上下文）。要再往上仍然需要更大的显存，但"必须牺牲读图"已经不是理由。

> 顺带一条更正：`--max-context` 超过 262144 时的警告来自 GGUF 里的一个陈旧 key
> （模型实际 `max_position_embeddings = 1048576`），可以安全忽略。

---

## 10. 依赖与致谢

- 引擎：[saatvik-viniak/Strata](https://github.com/saatvik-viniak/Strata)，我们用官方 0.1.99 包
  （release 在 [Niko1221/Strata](https://github.com/Niko1221/Strata/releases)）
- 补丁与运行配方：[Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop](https://github.com/Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop)
- 模型权重：[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)，
  DFlash2 草稿器来自 `RadixArk/Qwen4-35B-A3B-Dflash2`

补丁文件与专家热度表来自上述参考仓库，本仓库不复制它们，只记录使用方式。模型权重遵循其原始许可。

---

## 11. 目录

```
├── README.md                    这份文件：结论与操作
├── AGENTS.md                    运维手册：参数依据、已否决清单、踩坑全表
├── profiles/
│   ├── gen-profiles.py          生成六档 profile（唯一配置源头）
│   └── example-run-32k.json     示例，仅作说明
└── scripts/
    ├── serve-tier.sh            统一启动入口：serve-tier.sh 32k|64k|128k|262k|512k
    ├── start-*.cmd              Windows 双击入口（转调 WSL）
    ├── setup-wsl.sh             装依赖 / CUDA / 取源码 / 打补丁 / 编译
    ├── prepare-models.sh        GGUF → trunk / IQ pack / 专家表 / DFlash2 包
    ├── setup-vision.sh          编译 CPU 读图器 + 布置 mmproj
    └── bench-tier.py            参数 A/B 基准
```

生成的 `profiles/run-*.json` 含本机绝对路径，已在 `.gitignore` 中排除。

---

## 12. 隐私说明

本仓库**不含**任何 API 密钥、端口口令、账户信息或本机绝对路径：

- 密钥一律通过 `STRATA_API_KEY` 环境变量传入，脚本中无默认值
- 路径一律使用 `$HOME` 或 `/path/to` 占位
- 生成的 `profiles/run-*.json` 含绝对路径，已加入 `.gitignore`
