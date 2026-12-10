# Qwen4-35B-A3B on RTX 5070 Laptop (8 GB VRAM)

在 **8 GB 显存**的笔记本上把 **Qwen4-35B-A3B**（MoE，总参数 35B、激活 3B）跑到 **32K 档 110 tok/s**，
带 **DFlash2 草稿加速**、**最长 512K 上下文**和**视觉读图**。

引擎是 [Strata](https://github.com/saatvik-viniak/Strata)，官方 0.1.77 Linux CUDA 13 包，无需编译。
参考配置来自 [Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop](https://github.com/Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop)，
本仓库记录的是在**另一套硬件**（Blackwell sm_120 + 无 AVX-512 的 CPU）上重新走通的过程与实测差异。

> **每个参数为什么是这个值、什么已经试过不行、改之前必须知道什么，都在 [AGENTS.md](AGENTS.md)。**
> 这份 README 只讲结论和操作。

---

## 1. 成果

| 档位 | 上下文 | 解码 | 长上下文实测 | 定位 |
| --- | ---: | ---: | ---: | --- |
| 32K | 32,768 | **100–122（中位 110）** | 2.6 万 → 110 | 日常问答、写代码 |
| 64K | 65,536 | **97–103（中位 100）** | 5.2 万 → 100 | 3–5 万字文档 |
| 128K | 131,072 | 87–96（中位 95） | 10.4 万 → 95 | 中型仓库、整本长文档 |
| 262K | 262,144 | **92–94（中位 93）** | 18.8 万 → 93 | 长篇技术文档、检索 |
| 512K | 524,288 | 35–70（中位 58） | 23.0 万 → 58 | 超大材料一次塞入 |

> 解码列是 0.1.77 + 现行参数的多轮中位，长上下文列是其中一次实测。
> 这台机器**同配置单次测量波动 ±25%**，比较两个方案必须交替跑多轮取中位，单次结果没有判断力。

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
| 驱动 / CUDA | 621.24 / 13.2（WSL 专用源） |
| 引擎 | Strata **0.1.77**（官方 Linux CUDA 13 包，`archs 75;86;89;120`） |

模型：`unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-IQ4_XS`（约 30.6 GiB，两分片）。

---

## 3. 五档怎么选

**主力仍是 32K**（唯一开会话缓存的档）。但 2026-12-10 起五档的差距比过去小得多：
引擎走"全池热晋"（16.25 GiB 全专家常驻内存 + 弹性 KV + PCIe 异构分担）后，
512K 从 37.7 拉到 104.9 tok/s，262K 从 106.8 到 119.9，不再有"长档必然腰斩"的现象。

五档只差这几个参数，其余完全一致：

| 参数 | 32K | 64K | 128K | 262K | 512K | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `--max-context` | 32768 | 65536 | 131072 | 262144 | 524288 | 输入+输出合计上限 |
| `--kv` | k8v4 | k8v4 | k8v4 | k8v4 | k8v4 | 五档统一，Key 保留 INT8 |
| `--expert-cache` | auto | auto | auto | auto | auto | 引擎按剩余显存自定（1162–1613 槽） |
| `--spec` | 6 | 6 | 6 | 6 | **4** | 草稿窗口 |
| `--lookup-chain` | **4** | 不设 | 不设 | 不设 | 不设 | 32K 加查表链，见 4.9 |
| `--conversation-cache-mib` | **2048** | 不设 | 不设 | 不设 | 不设 | 32K 显式开会话缓存，见 4.10 |

> 每个值的实测依据见 [AGENTS.md 第 4 节](AGENTS.md)。
> **不要加 `--resident-budget-gib`，也不要加 `--kv-resident`**：两者只要出现任意一个，
> 引擎就退回"部分专家补集 + 其余读盘"模式，并静默关闭 `--kv-grow`
> （日志 `--kv-grow is off`）。实测五档 decode 因此差 9%–178%，详见 AGENTS §4.12。

其余共有：`--prefill 2048`、`--kv-grow`、`--vram-reserve-mib 512`、`--ram-keep-gib 2`、
`--adapt-every 12 --adapt-swaps 64 --adapt-decay 0.90`、`--vision`、DFlash2 selector 包与 `--mtp-draft-vocab`；
`STRATA_PREFILL_LM_TOKENS=6144`（与 `--prefill 2048` 三倍咬合，见 AGENTS §4.8）。
32K–262K 四档另加环境变量 `STRATA_POOL_CORES=8-23`。

---

## 4. 部署

### 0. 前置

- Windows 11，BIOS/系统已启用虚拟化；WSL2 可用（`wsl --install --no-distribution` 后重启）
- 磁盘：WSL 虚拟磁盘约 47 GB（CUDA 6.7 + 模型 33 + 构建树 2.5 + 系统）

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

> WSL 3.x 不识别 `[wsl2]` 段里的 `autoMemoryReclaim` / `sparseVhd`，要放到 `[experimental]`。
> `autoMemoryReclaim` 必须关掉——否则专家内存池的页缓存会被当闲置内存回收，每轮换入都要重读磁盘。
>
> **`memory` 至少给 26 GB**（31–32 GB 物理内存的机器）：全池热晋固定占用约 20.2 GiB
> （16.25 GiB 专家 + 3.98 GiB 锁页 KV + 运行时缓冲），32K 档还要留出会话缓存所需的
> 196 MiB + 2560 MiB floor。实测 22 GB 时 32K 只能二选一（日志 `skip parking`），
> 24 GB 仍差 44–70 MiB，26 GB 才两全（`parked 7761 tokens in 82.1 ms`、切回 TTFT 0.36 s）。
> `memory` 只是上限，vmmem 按需增长到 20–22 GB 就停，不会立刻占满。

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
# Linux x86_64 CUDA 13 包（约 685 MB）
curl -L -o q4lite.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.29/strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz
mkdir -p ~/qwen4-engine/0.1.77 && tar xzf q4lite.tar.gz -C ~/qwen4-engine/0.1.77
~/qwen4-engine/0.1.77/strata --version      # 应输出 strata 0.1.77
```

装完建议 `sha256sum` 对一遍 release 里的 `SHA256SUMS.txt`。包里自带 `libcublas.so.13` 等依赖。
**DFlash2 需要 `--mtp-draft-vocab`**，用包里自带的 `terminal/data/draft_vocab.bin` 即可。

旧版目录可以留着，`STRATA_ENGINE=$HOME/qwen4-engine/0.1.76/strata` 就能一键回滚。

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

- **PCIe**：主机→显存 28.6 GB/s（PCIe 5.0 x8）
- **CPU 专家内核**：引擎自报 `AVX-2`（无 AVX-512 时自动降级）
- **视觉**：640×400 PNG 约 263 prompt token；预填充 78.5 tok/s、解码 39.1 tok/s
- **KV 流式**：512K 档 `99.2% of block reads hit VRAM`；64K 档 `99.66%`
- **引擎启动**：约 30 秒（读 19 GB 主干 + 铺专家进内存）

长上下文实测（灌入接近上限的真实 prompt）：

| 档 | prompt | 预填充 | TTFT | 解码 | 5 针检索 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 25,993 | **1928 tok/s** | 13.6 s | 109.7 tok/s | 5/5 |
| 64K | 52,033 | **1787 tok/s** | 29.2 s | 99.7 tok/s | 5/5 |
| 128K | 103,903 | **2371 tok/s** | 43.8 s | 95.3 tok/s | 5/5 |
| 262K | 188,533 | **2038 tok/s** | 93.6 s | 93.1 tok/s | 5/5 |
| 512K | 230,533 | **2101 tok/s** | 110.0 s | 58 tok/s（35.0–69.7） | 5/5 |

**解码那一列要看清口径**：它是"刚预填充完、生成前约 115 token"的速率。同一份材料换成强制写 900 token
的长回答，262K 档约 53 tok/s，比短答低 30%——长生成时专家缓存漂移是结构性的，调参改不掉。
所以对比要分三个口径：解码（上表）、端到端（含预填充）、会话首轮（含冷启动）。

预填充反而比解码稳定：同一配置多轮落在 1787–2371 之间（±14%），而解码能差一倍。

**CPU 和 GPU 是同时吃满的**（32K 档实测 GPU 88–95%、CPU 87–97%）。这是 8 GB 显存的必然结果：
10240 个专家里只有 1162–1613 个留在显存，其余 8600 多个由 16 个 E 核 pool worker 现算——
它们的权重在内存池里（`loaded 16.25 GiB`），不再读盘，这是"全池热晋"带来最大跨度的原因。
每个 token 都是 CPU + GPU 协同产物，任一侧再快也提不上去。

---

## 6. 几个关键取舍

1. **放弃 MTP，用 DFlash2。** MTP Q8 要 1.87 GiB，8 GB 卡放不下（草稿层被静默丢弃）；
   MTP Q2 装得下但接受率 20.7%、解码从 21.4 掉到 9.1。DFlash2 只要 242 MiB。
   参考机是 AVX-512 所以 MTP 是正收益——**同一套参数换硬件，结论会反过来**。

2. **保留视觉，代价是缓存槽位。** 在 8 GB 上"视觉常驻"和"大缓存"互斥：128K 档
   关视觉可上 1500 槽（58.6 tok/s），保留视觉只有 1000 槽（40.7）。本仓库选择保留读图能力。

3. **每换一次引擎，`--spec` 和 `--kv` 都要重测。** 已实测三个版本三个答案：
   `--spec` 0.1.73→2、0.1.76→4、0.1.77→6；KV 在 0.1.77 上 32K/262K 反过来是 k8v4 更快。

4. **不加任何未验证的上游开关。** 试过 #8693、#8684，收益要么来自各自主张不到的基座，
   要么落在这台机器的噪声带里。0.1.77 与 0.1.76 的 1081 个 `STRATA_*` 开关名完全一致。

5. **参数层面已经拿完。** 相对 0.1.73 时代接近翻倍；再往上只有换更小的量化包（会掉精度）或加内存。

---

## 7. 已知限制

- **8 GB 显存放不下两套**：五档互斥，切换要重启 + 1–3 分钟加载
- **32K 档加载后仅剩约 570–640 MiB 显存**：再开 GPU 版视觉（约 1.1 GB）会 OOM，所以视觉走 CPU
- **更高精度量化不可行**：`Q5_K_XL`（约 24 GB）/`Q6_K_XL`（约 27 GB）超出 21 GB 的 WSL 内存
- **不支持 docx/pdf 直读**：接口只接受文本与图片
- **视觉走 CPU**：编码占用 12 线程，那几秒内解码会略降
- **"专家全常驻"本机做不到**：需要 23–24 GB，超过 22 GB 的 WSL 上限

---

## 8. 最常撞的坑

| 现象 | 原因 | 解决 |
| --- | --- | --- |
| `unknown argument: serve` | `serve` 不是子命令 | 写成 `strata --serve ...` |
| 草稿层被静默丢弃，解码腰斩 | 8 GB 卡放不下 MTP Q8 | 换 DFlash2 |
| 0.1.76 起 `--draft dflash2` 启动即退出 | 新引擎要求草稿词表 | 加 `--mtp-draft-vocab .../draft_vocab.bin` |
| 64K/512K 沿用旧参数只有 30–40 tok/s | 同时给了 `--kv-resident` 与正数 `--resident-budget-gib`，引擎退回"部分专家补集 + 读盘"并静默关闭 `--kv-grow` | 两者都删，只留 `--kv-grow`；见第 3 节 |
| `content` 为空字符串 | 短 `max_tokens` 被 `reasoning_content` 吃光 | `max_tokens ≥ 200` |
| 任务管理器 GPU 占用一直 0% | CUDA 计算不计入"3D"统计，WSL 进程也看不到 | 用 `nvidia-smi` 看 |
| 同一配置两次测出 52 和 80 | 波动 ±25%，单次 A/B 把噪声当优化 | 交替各 4 次比中位 |
| 删了文件磁盘没变 | 安全删除钩子把它送进了回收站 | 清 `$RECYCLE.BIN` 里本项目的条目 |

完整的 28 条见 [AGENTS.md 第 7 节](AGENTS.md)。

---

## 9. 与「8 GB / 80 tok/s」那份记录的对比

社区里有份 [wiseaser/qwen4-35b-on-8gb-vram-80toks](https://github.com/wiseaser/qwen4-35b-on-8gb-vram-80toks)：
RTX 3060 8 GB、i5-12490F（同样无 AVX-512）、31.8 GiB，Strata 0.1.74 Windows 原生版，
MTP `--spec 2`、`--expert-cache auto`（2014 槽）、128K 档、**不启用视觉**、专用推理机。
报告解码 68.9–87.1 tok/s。

逐项复现后，差距不在内存（显存外专家只有 13.55 GiB，14.5 GiB 预算早已全覆盖；把 WSL 抬到 27 GB 反而更慢），
而在**专家缓存槽位**：128K 档 1000 → 1500 槽，40.7 → 58.6 tok/s（+44%）。
**真正卡住的是"视觉常驻"与"大缓存"在 8 GB 上互斥**——那份记录的 68.9 tok/s 以不启用视觉为前提。

本仓库选择保留视觉，所以 32K 档 110 tok/s 是"带读图能力"的上限；要再往上需要更大的显存。

> 顺带一条更正：`--max-context` 超过 262144 时的警告来自 GGUF 里的一个陈旧 key
> （模型实际 `max_position_embeddings = 1048576`），可以安全忽略。

---

## 10. 依赖与致谢

- 引擎：[saatvik-viniak/Strata](https://github.com/saatvik-viniak/Strata)，我们用官方 0.1.77 包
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
│   ├── gen-profiles.py          生成五档 profile（唯一配置源头）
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
