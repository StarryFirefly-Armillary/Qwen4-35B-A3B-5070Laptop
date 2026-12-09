# AGENTS.md — 运维手册

给 agent 和未来的自己看的。`README.md` 讲"是什么、怎么装、能跑多快"；
这里讲**每个参数为什么是这个值、什么已经试过不行、改之前必须知道什么**。

改任何参数前先把第 3 节（测量方法论）读完。这台机器的噪声会骗人，历史上至少三次把噪声当成了优化。

---

## 0. 现状（2026-12-09）

引擎 **0.1.77**，五档，全部实测过。当前数字：

| 档位 | 上下文 | KV | spec | 解码（多轮中位） |
| --- | ---: | --- | ---: | ---: |
| 32K | 32,768 | k8v4 | 6 | 110 |
| 64K | 65,536 | k8v4 | 6 | 100 |
| 128K | 131,072 | int8 | 6 | 95 |
| 262K | 262,144 | k8v4 | 6 | 93 |
| 512K | 524,288 | q4_0 | 4 | 58 |

**瓶颈锁死在三处**：专家在 CPU 上算、预填充要读 79 GB 专家数据、KV 在 262K 以上溢出到锁页内存。
参数层面能拿的已经拿完（相对 0.1.73 时代接近翻倍）。再往上只有两条路：换更小的量化包（会掉精度，用户已排除）或加内存。

---

## 1. 硬约束

| 项目 | 值 | 后果 |
| --- | ---: | --- |
| 物理内存 | 31.4 GB | 开机后 Windows 常驻约 7–10 GB |
| WSL 上限 | 22 GB（`.wslconfig`） | WSL 内 `available` 约 19–20 GiB |
| 显存 | 8 GB（8151 MiB） | 32K 档加载后只剩 570–640 MiB |
| CPU | 8 P + 16 E，共 24 逻辑核，**无 SMT** | 无 AVX-512，只有 AVX2 |
| 磁盘 | C/D 同一块 NVMe | swap 与专家读抢同一块盘 |

三条由此推出的硬结论，别再试图绕过：

1. **"专家全常驻"在本机不可能。** 19 GB 模型 + 2.6 GB 锁页 KV + 1.5 GB 运行时 ≈ 23–24 GB，
   超过 22 GB 上限。曾把 `.wslconfig` 抬到 27 GB，系统直接 OOM 强制退出、WSL 句柄损坏，重启才恢复。
2. **pagefile 帮不到 WSL。** WSL 是硬顶虚拟机，Windows 的页面文件对它无效；而就算 Windows 换出成功，
   换页 I/O 也会和专家读抢同一块 NVMe，方向是负的。
3. **抬 `--resident-budget-gib` 会反向。** 见 4.4，引擎会主动放弃页缓存。

---

## 2. 配置的唯一入口

**只有两处可以改参数**：

| 文件 | 作用 |
| --- | --- |
| `profiles/gen-profiles.py` | 生成五档 profile（`profiles/run-{32k,64k,128k,262k,512k}.json`） |
| `scripts/serve-tier.sh` + `start-*.cmd` | 启动入口 |

- 本地 `qwen4-adapt/gen-profiles.py` 与 `publish/profiles/gen-profiles.py` **两份必须同步**。
  本地版 `ENGINE` 硬编码路径，发布版用 `STRATA_ENGINE_DIR` 兜底。
- **不要手改 `profiles/run-*.json`**：它是生成物，含本机绝对路径，已在 `.gitignore` 里。
- 改完必须重新 `python3 gen-profiles.py`，再用真实 profile 冒烟一次（不是用测试脚本的临时覆盖）。
- 分档参数集中在字典里，别散落到各处：

```python
KV   = {"32k": "k8v4", "64k": "k8v4", "128k": "int8", "262k": "k8v4", "512k": "q4_0"}
SPEC = {"32k": "6", "64k": "6", "128k": "6", "262k": "6", "512k": "4"}
TIER_ENV = {tier: {...}}   # 按档覆盖 COMMON_ENV，必须用 {**COMMON_ENV, **TIER_ENV.get(tier, {})} 合并
```

> 坑：`TIER_ENV` 曾经定义了却从没参与 `cfg["env"]` 组装，262K 的 `QSA_ROWS` 白跑了好几轮（踩坑 25）。

---

## 3. 测量方法论（先读，否则一切结论不可信）

### 3.1 噪声

- **同配置单次测量波动 ±25%**（512K 档测出过 28 和 78）。
- **解码波动大、预填充稳**：预填充同配置多轮落在 ±5~14%，解码能差一倍。
- **页缓存随会话变热**，同一配置连续测会单调上升（20 → 22 → 32 → 42），这是假趋势。
- **262K 有"低模式"**（解码 60 上下、预填充同步掉 5–8%）。一部分来自 P 核争抢（钉住池之后收敛到 92–94），
  一部分是整机干扰——**同轮预填充也掉**那种才是环境问题。

### 3.2 规矩

1. **必须交替 A/B 多轮取中位**，单次比较没有判断力。
2. **单次差异 < 20% 一律当噪声**。
3. **对照组必须能摘掉被测变量本身**。profile 里可能已经写了某个环境变量，测试脚本的 `env=""`
   只是"不额外覆盖"，不是"清空"——用 `MIG_UNSET=<VAR>` 显式摘除。
4. **判断"慢"要看是否触发 `requests may stall` / 预填充掉一半**，那才是真回归。
5. **口径必须标清**：短答案 / 长答案、单轮 / 多轮、冷态 / 热态不能混着写。

### 3.3 精度验证

- 10 针测试（5 个中文代号 + 5 个六位数字）：32K 三种 KV 全 10/10，262K 的 k8v4 也是 10/10。
- 5 针检索（`bench-migrate.py` 自带）：每轮都应是 5/5。
- **回答指纹**：`bench-migrate.py` 现在会记 `ans_md5` / `ans_len`。`temperature=0` 下同一 prompt
  不同配置应逐字相同——这是"只挪内存布局、不改数值"这类改动最直接的证据。

### 3.4 测试脚本

| 脚本 | 用途 | 关键环境变量 |
| --- | --- | --- |
| `bench-migrate.py` | 主基准：每档灌约 72% 上下文的 5 针 prompt，出速度 + 检索 | `MIG_EXE` `MIG_ENV` `MIG_ARGS` `MIG_ADD` `MIG_UNSET` `MAX_TOK` |
| `bench-prec.py` | 10 针精度（`bench-prec.py 32k:int8 32k:k8v4`） | — |
| `bench-long.py` / `bench-steady.py` | 长答 vs 短答对照、口径验证 | — |
| `screen.py` | 多配置交替 A/B、多轮取中位 | `--tier --rounds --configs`，每项可带 `env`/`kv`/`args`/`exe`/`unset` |

`MIG_ARGS` 只改**已有参数的值**（`--resident-budget-gib=15`），`MIG_ADD` 是追加新参数。

---

## 4. 五档参数的来源

只列**实测得出**的项，没有依据的不写。

### 4.1 `--max-context` / `--kv-resident`

| 档 | max-context | kv-resident | 说明 |
| --- | ---: | ---: | --- |
| 32K | 32,768 | 不设(=0) | KV 全进显存，加载后剩 570–640 MiB |
| 64K | 65,536 | 20,480 | KV 约 720 MB，全塞显存会 OOM（踩坑 18） |
| 128K | 131,072 | 20,480 | 同上 |
| 262K | 262,144 | 20,480 | KV 约 2.6 GB，其余溢出到锁页内存 |
| 512K | 524,288 | **32,768** | q4_0 下每 cell 减半，同预算多留一半；见下 |

512K 的 `--kv-resident` 从 20480 抬到 32768（q4_0 基座，23 万 token，两轮交替）：

| kv-resident | 解码 | 预填充 | 显存余 |
| ---: | --- | ---: | ---: |
| 20480 | 33.2 / 34.7（中位 34.0） | 1401 | 1087 MiB |
| **32768（现行）** | 53.8 / 42.1（中位 48.0） | 1531 | 1019 MiB |
| 65536 | 59.3 / 44.9（中位 52.1） | 1536 | 837 MiB |

两对两胜，解码 +41%、预填充 +9%。65536 落在噪声内（基线自己就 47–62）且显存少 182 MiB，不取。

### 4.2 `--kv` 类型（随引擎反转，必须重测）

**0.1.77 上**：

| 档 | int8 | k8v4 | q4_0 | 采用 |
| --- | ---: | ---: | ---: | --- |
| 32K（三轮交替） | 88.4 | **103.7** | 103.3 | k8v4 |
| 128K（三轮，spec6） | **95.3** | 90.4 | — | int8 |
| 262K（两轮） | 60.6 | **92.6** | 91.6 | k8v4 |
| 512K | — | — | 只能 q4_0 | q4_0 |

> **0.1.76 上"只有 512K 值得 4-bit"的结论已作废**：那一版 32K 用 k8v4 会慢 20–40%。
> 选 k8v4 而不是同速的 q4_0，是因为它保住 8-bit key。

512K 为什么非 q4_0 不可：这一档 74% 的时间在等专家从 SSD/页缓存读进来，KV 只占 26%；
`--kv q4_0`（Hadamard 旋转后的 4-bit）一次省两处——显存 KV 减半、锁页内存 KV 从 3.98 GiB 降到约 2 GiB，
省出的 RAM 全部变成页缓存。交替各三轮：k8v4 中位 34、q4_0 中位 49（**+43%**），10 针精度都是 10/10。

逐档扫过（int8 为基准）：32K 持平但预填充慢 8%、64K 略差、128K 持平、262K 解码快但预填充慢 6%，
**只有 512K 两头顶都赢**。

### 4.3 `--spec`（三个引擎三个答案）

| 引擎 | 最优窗口 | 依据 |
| --- | ---: | --- |
| 0.1.73 | 2 | 32K 短 prompt：spec2 53.9 / spec4 45.9 / spec6 39.8 |
| 0.1.76 | 4 | 19K 针检索：spec4 96.2 / 113.2 |
| **0.1.77** | **6** | 26K 三轮交替：spec2 64.3 / spec4 91.5 / **spec6 99.3** / spec8 88.4 |

0.1.77 的 6 正好等于 8 GB Blackwell 的 `--draft-cap` 默认值。
**512K 例外**：四对四，spec4 中位 59.5、spec6 39.4 —— 那一档保留 4。

**换引擎后必须重测这一项，别照抄。**

### 4.4 `--resident-budget-gib`（不是越大越好）

| 档 | 预算 |
| --- | ---: |
| 32K | 14.5 |
| 64K | 14 |
| 128K | 13 |
| 262K | 13 |
| 512K | 10.5 |

**262K 档 13 → 15/16 是反效果**（7 次交替，188,533 token）：

| budget | 预填充中位 | TTFT | 解码中位 |
| ---: | ---: | ---: | ---: |
| **13（现行）** | **1,970** | 95.6 s | **93.6** |
| 15 | 1,360 | 131.4 s | 44.9 |
| 16 | 1,320 | 143.4 s | 34.1 |

机制在引擎日志里，三行原文：

```
budget 13: file tier reads through the file cache (13.0 GiB to be taken, 3.2 GiB read from files:
           the file cache can keep the ones that come back)
budget 15: file tier reads unbuffered        (15.0 GiB to be taken, 1.2 GiB read from files:
           the file cache cannot keep them)
budget 16: file tier reads unbuffered        (16.0 GiB to be taken, 0.2 GiB read from files:
           the file cache cannot keep them)
```

常驻变多了，但引擎判断页缓存留不住回来的专家，**主动把文件层从 `through the file cache` 切成 `unbuffered`**——
拿一级缓存换掉了二级缓存。回答 md5 七次全同，精度没变，纯粹是慢了。

**13 是"专家常驻 + 页缓存"能共存的最大点**，不是随手填的。

512K 档另有上限：KV 已在锁页内存占 3.98 GiB，budget 提到 12.5 会让页缓存摔到 3 GiB 以下，
专家全部回 SSD —— 预填充 161 s → 374 s、解码 21.7 → 8.4。**这一档不能超 10.5。**

### 4.5 `--expert-cache`（1700 是显存临界点）

| 档 | 槽位 |
| --- | ---: |
| 32K / 64K | 1600 |
| 128K | 1000 |
| 262K | 1400 |
| 512K | 1000 |

同会话配对（0.1.73 时期的数据，只看相对高低）：

| 变体 | 解码 | 命中率 | 显存余 |
| --- | ---: | ---: | ---: |
| 32K cache 1000 | 42.9 | 59.6% | 1543 MiB |
| 32K cache 1700 | 51.1 | 67.9% | 405 MiB |
| **32K cache 1600** | 55.0 / 59.3 / 59.7 | 77–83% | **569 MiB** |
| 128K cache 1000 | 39.4 | 55.9% | 1519 MiB |
| 128K cache 1250 | 37.0 | 55.6% | 1113 MiB |
| 512K cache 1000 | 18.1 | 54.7% | 929 MiB |
| 512K cache 1250 | **9.8** | 51.2% | 523 MiB |

**1700 槽是临界点，降到 1600 反而更快**：1700 时只剩 405 MiB 显存，验证窗口（每轮 6 token 的 device arena）
会被饿死，甚至启动就报 `verify: the device arena does not fit`；降到 1600 后余量 569 MiB，32K 从 45–54 跳到 55–60。

**只有 32K/64K 加缓存有收益**。128K/512K 加缓存在这两档反而更差，因为那两档 KV 走流式、
显存余量只有 0.9–1.5 GB，挤掉预填充和验证缓冲。

**上限也试过，别加**：128K 从 1000 加到 1800，预填充 1718 → 921 tok/s；
32K/64K 加到 1950 直接触发 `requests may stall`，预填充掉到 935 / 1103。
日志里的"剩余显存"是预填充的预留，不是可用的。

### 4.6 `STRATA_PREFILL_LM_TOKENS=16384`（预填充 +34%）

预填充 74% 的时间在等专家从 RAM/SSD 流进来。分层预填充把 prompt 切成"超级块"，
同一块里的 token 只需把用到的专家搬一次 —— 块越大重复搬运越少：

| LM_TOKENS | 预填充（23 万 token） |
| ---: | ---: |
| 6144（原） | 1488 / 1548 |
| 8192 | 1565 / 1743 |
| 12288 | 1937 / 1949 |
| **16384（现行）** | **2013 / 2044** |
| 24576 | 1774 |
| 32768 | 1987 |

16384 是最优点，再大回落（可能超级块与 prompt 长度除不尽、末块空转）。各档都受益：
32K +28%、64K +17%、128K +31%、262K +23%、512K +34%。**显存占用不变**，解码不受影响。

### 4.7 CPU 池：`STRATA_POOL_STATIC=0` + `STRATA_L3_PF=0` + `STRATA_POOL_CORES=8-23`

本机 8 P + 16 E。引擎默认"静态行切片 + L3 预取"同时开，在混合核上互相拖累：
快核要等慢核，L3 预取又放大这个等待（上游 issue #7154，PR #8693 修的正是这条）。

同一份 26K prompt、两轮配对：

| 设置 | 解码 | 5 针 |
| --- | ---: | ---: |
| 默认（静态 + L3 预取） | 66.0 / 77.1 | 5/5 |
| **两者都关** | **86.4 / 102.6** | 5/5 |

再把池整体挪到 E 核（默认 22 个 worker 铺满 1–22，结果是 7 个在 P 核、15 个在 E 核，
每 token 都要等最慢的 E 核 worker；host 线程和 CUDA 驱动又挤在 0 号核）：

| 档位 | 默认布局 | 池在 E 核 | 变化 | 轮次 |
| --- | ---: | ---: | ---: | ---: |
| 32K | 93.7 | **109.7** | **+17%** | 3 |
| 64K | 84.2 | 96.6 | **+15%** | 2 |
| 128K | 75.3 | 90.3 | **+20%** | 2 |
| 262K | 82.1（72.1–94.1） | **93.1（91.9–93.6）** | **+13.5%** | 4 |
| 512K | 49.5 | 36.6 | 无差（0.1.76 上测） | 2 |

四臂对照（32K，3 轮，k8v4 + spec6）：

| 布局 | worker | 解码 | 相对默认 |
| --- | ---: | ---: | ---: |
| 默认（`all`，1–22） | 22 | 93.7 | — |
| **`STRATA_POOL_CORES=8-23`（只 E 核）** | 16 | **109.7** | **+17%** |
| `STRATA_POOL_CORES=1-7`（只 P 核） | 7 | 86.1 | −8% |
| `--pool-affinity measure` | 22 | 93.3 | ±0% |

**最后一行是个坑**：WSL2 里引擎检测不到混合核——日志打
`--pool-affinity measure: this CPU is not a hybrid one; the layout stays all`，
因为 24 个核的 `cpu_capacity` 全是 1024、`/sys/devices/cpu_core` 不存在。
所以 `auto`/`p-cores`/`measure` 在 WSL2 下全是空操作，**只有手写 `--pool-cores` 能拿到那 17%**。

512K 不加：该档瓶颈是 KV 溢出与页缓存压力，池放哪都一样。

`8-23` 再叠 `STRATA_AUX_CPUS=1-7`（辅助线程钉 P 核）预填充能到 2396–2522，但解码塌过一次 32.4（另一轮 97.7），不稳，弃。

### 4.8 其余共有参数

`--prefill 2048`、`--vram-reserve-mib 512`、`--ram-keep-gib 2`、
`--adapt-every 12 --adapt-swaps 64 --adapt-decay 0.90`、`--vision`、
`--draft-model` DFlash2 selector 包、`--mtp-draft-vocab terminal/data/draft_vocab.bin`（0.1.76 起必需）。

`STRATA_PREFILL_CPU_SHARE_NT=32`：**0.1.73 上它是 +20% 的关键，0.1.76 的分层预填充路径下完全无效**，
保留只为回滚兼容。不要把它的历史收益算进现在的配置。

`STRATA_PF_FUSED=0` 是对的（打开后预填充 1421 → 1285–1324，慢 6–10%）。

---

## 5. 已否决清单（带数字，避免重复尝试）

### 5.1 上游 PR

| PR | 声称 | 本机实测 | 判定 |
| --- | --- | --- | --- |
| #8693（AVX2 寄存器 / PLE 预取 / DFlash2 裁剪） | +21% 解码 | 32K +5%（噪声内）；**262K −17%** | 否，基座是 0.1.75.2 |
| #8684（sm_80+ 注意力、TC 融合） | +37~47% | 262K 单次 +13%，**交替 4 次后无差异** | 否，噪声 |
| #8734 / #8516 | +10~11% | 基座 0.1.75.2 在 262K 比 0.1.76 低 17% | 否，抵不过基座劣势 |
| #8801 `STRATA_STAGER_CPUS` | host 线程钉核 | **0.1.76/0.1.77 二进制里没编入** | 需重编 |
| #8859 `STRATA_PCIE_FAST_LINK` | PCIe 快链 | 同上未编入；且 GPU 命中仅 31% | 需重编，不乐观 |
| #8836 DFlash2 四开关 | +0.5~1.5% | 0.1.77 里未编入；收益低于噪声底 | 否 |
| #8916 `STRATA_HC_FAST` | — | 未编入 | 需重编 |
| #8860（8-PR 合并栈，98 文件） | 最高 +30.6% | **OPEN 未合并** | 等它进 main 再评估 |

> 0.1.77 与 0.1.76 的 `STRATA_*` 开关名 **1081 个完全一致，零新增零删除**。
> 所以"0.1.77 才合入 #8211 那批内核"是误判，那些开关 0.1.76 里本来就有。

### 5.2 0.1.76 原生开关整轮扫描（262K，188,533 token）

| 开关 | 预填充 | 解码 | 专家命中率 | 判定 |
| --- | ---: | ---: | ---: | --- |
| 基线（三轮） | 2009 / 2017 / 2009 | 76.7 / 63.4 / 70.2 | 32.3% | — |
| `--expert-cache-per-layer` | 1904 | 35.2（冷） | **30.6%** | 否，命中率反降 |
| `--expert-cache-cpu-order` | 2011 | 70.8 | 31.1% | 噪声 |
| `--resident-experts` | 1989 | 64.3 | 31.4% | 噪声 |
| `STRATA_SELECT_LONG=1` | 2007 | 76.1 | 31.3% | 空操作（内核未编入） |
| `--prefill-head-alias` | — | — | — | 启动即拒，要 `--short-read 0` + `--expert-cache 1/auto` |
| `STRATA_IO_PF_THREADS=16` | 1998 | 74.4 | — | ±1% |
| `STRATA_COLD_OVERLAP=8` | 1992 | 76.4 | — | ±1% |
| `--ple-io direct` | 1900 / 2009 | 46.6 / 69.2 | — | 与 mmap 无差 |

`--expert-cache-per-layer` 的承诺没兑现：帮助说按层分发能到 21–70%，实测 1400 槽摊到 26 层、
每层只剩 54 个，仍不够覆盖一层热专家。

**预填充的瓶颈不是 I/O 并行度，是带宽本身**：18.8 万 token 的 prompt 读了 86.1 GB 专家
（OS 实际读 106.5 GB，20% 读放大），加线程、加冷读重叠都不动。

### 5.3 其他

| 项 | 实测 | 判定 |
| --- | --- | --- |
| `--kv fp8`（E4M3） | 预填充 1143/949、解码 14.5/17.9 | 否，KV 回到 int8 体积把页缓存挤掉 |
| `STRATA_ADAPT_OVERLAP_RESIDENT=1` | 四对配对 +29.3 / −13.0 / +1.1 / +1.6 | 否，中位只差 1.35 |
| `STRATA_SM120_UNMEASURED=1` | 32K 77.6 对 77.2 | 噪声（0.1.76 已编入该内核） |
| `STRATA_NV8211=1` | 82.0 对 77.2（+6%）；叠在池布局上被吃掉 | 否 |
| `STRATA_PLE_COMPACT=1` | 三轮 85.0 对 87.7 | −3% |
| `STRATA_PLE_COPY_STREAM=1` | 87.2 / 84.9 | 噪声 |
| `STRATA_EXPERT_V2K=1` | 83.3 对 82.1 | 噪声（IQ4_XS 走不到 v2k 内核） |
| `STRATA_HC_Q8=1` | 84.8 对 82.1 | 噪声，且非 bit-exact |
| `STRATA_GR_DOWN_TG=2` | 83.8 对 85.7 | −2% |
| `--pool-tasks 138` | 76.3 对 82.1 | −7% |
| `STRATA_QSA_ROWS=1`（262K） | 78.7 对 82.0 | 无收益 |
| 借出区（lend region）调 `--prefill` 1024/1536/auto | 预填充 1140–1407 | 无变化，借出区依然 0 个能进内存 |
| 关视觉换更大缓存 | 128K 1000 → 1500 槽：40.7 → 58.6 | 有收益，但会失去读图能力，不取 |

---

## 6. 引擎迁移记录

| 版本 | 结果 |
| --- | --- |
| 自编 0.1.73 + 4 补丁 | 官方 0.1.75.1 拒绝 Qwen4 的 DFlash2 包（`the pack's shape is not the Flash-Next drafter`），只能自编 |
| 官方 **0.1.76** | `--draft dflash2` 进主干，但需 `--mtp-draft-vocab`。同长度 prompt：32K +89%、64K +177%、128K +73%、262K +74%、512K +176% |
| 官方 **0.1.77**（App 0.2.29） | 32K +8%、64K +15%、128K +8%、512K +12%、262K 打平；**方差异显著收窄**（32K 82–92→90–92，512K 33–73→56–62）。另修了「思考结束后接代码块，答案被吞进 reasoning」的 bug |

回滚：0.1.76 目录原样保留，`STRATA_ENGINE=$HOME/qwen4-engine/0.1.76/strata` 即可。

**每次换引擎必重测 `--spec` 与 `--kv`**，两者都会反转。

---

## 7. 踩坑全表

| # | 现象 | 原因 | 解决 |
| --- | --- | --- | --- |
| 1 | `unknown argument: serve` | `serve` 不是子命令 | 写成 `strata --serve ...` |
| 2 | `the pack's shape is not the Flash-Next drafter` | 0.1.75.1 硬编码 Flash-Next 形状 | 自编 0.1.73 + 4 补丁（0.1.76 起不需要） |
| 3 | 草稿层被静默丢弃，解码腰斩 | 8 GB 卡放不下 MTP Q8（1.87 GiB） | 换 DFlash2（242 MiB） |
| 4 | exit 2，日志 `needs --native SHARD1, --spec T (T>=2) and --prefill CHUNK` | native(IQ) pack 必须同时给 `--spec` 与 `--prefill` | profile 里显式写 `--spec 6` |
| 5 | `--resident-cpu-experts requires --mmap-experts and a static --expert-profile` | 给了常驻预算却没给热度表 | 补 `--expert-profile` |
| 6 | `FileNotFoundError: .../runtime/xxx.log` | server.py 不创建日志目录 | 启动前 `mkdir -p $MODEL_ROOT/runtime` |
| 7 | 显存被白占、专家缓存变小 | 512K 档 KV 分流占 5.16 GiB 锁页内存，短对话也照占 | 缩短上下文（32K 档 KV 全进显存） |
| 8 | `--kv-grow` 看着加了但没生效 | 单卡 + profile 场景引擎主动关闭 | 靠 `--kv-resident` 手动分流 |
| 9 | Windows 上 `ln -sfn` 建软链不可靠 | 需管理员或退化为复制 10 GB | profile 的 `--ple-gguf` 直指 shard2 原件 |
| 10 | `objdump` 见 166 个函数含 zmm | AVX-512 内核由 CPUID 派发 | 实跑验证不崩即可 |
| 11 | `.wslconfig` 报"未知的键" | WSL 3.x 改了键位置 | `autoMemoryReclaim`/`sparseVhd` 移到 `[experimental]` |
| 12 | mmproj 有、模型却不认图 | 缺读图器 + 引擎参数缺 `--vision` | 编 `terminal/tools/vision/own`，profile 加 `vision` 段 |
| 13 | 图片请求变慢 | 图片走非 layer-major 预填充 | 设计如此，接受 |
| 14 | `content` 为空字符串 | 短 `max_tokens` 被 `reasoning_content` 吃光 | `max_tokens ≥ 200`，或渲染 reasoning 字段 |
| 15 | 删了 30 GB，磁盘可用没变 | 安全删除钩子把文件送进回收站 | 清 `$RECYCLE.BIN` 里本项目的条目，勿整体清空 |
| 16 | 预热阶段速度忽高忽低 | 页缓存 + 自适应层级初始状态 | 每个变体跑两轮，只取第二轮 |
| 17 | 任务管理器 GPU 占用一直 0% | CUDA 计算不计入"3D"统计，且 WSL 里的进程看不到 | 用 `nvidia-smi`；实测生成期间 GPU 88–95%、CPU 87–97% |
| 18 | 64K 档沿用 32K 参数会 OOM | 64K 的 KV 约 720 MB，32K 只剩 569 MiB 余量 | 加 `--kv-resident 20480` |
| 19 | 0.1.76 起 `--draft dflash2` 启动即退出 | 新引擎要求草稿词表 | 加 `--mtp-draft-vocab .../draft_vocab.bin` |
| 20 | 同一套参数换引擎后变慢 | `--spec` 与 `--kv` 都随引擎反转 | 0.1.73→2、0.1.76→4、0.1.77→6 |
| 21 | 同一配置两次测出 52 和 80 | 波动 ±25%，单次 A/B 把噪声当优化 | 交替各 4 次比中位；差异 <20% 不认 |
| 22 | 长 prompt 预填充只有 1500 tok/s，调 CPU 份额没用 | 瓶颈是专家被重复搬运 | 调大 `STRATA_PREFILL_LM_TOKENS` |
| 23 | 同一档测出两个 prompt 长度（188K / 226K） | 两份脚本共用 `2.05` 系数但除数不同（一个写死 6、一个 10） | 系数改实测 1.71，除数一律 `len(NEEDLES)` |
| 24 | 加 `--prefill-head-alias` 后引擎静默退出 | 它要 `--short-read 0` 且 `--expert-cache 1/auto`（拿输出头借缓存地盘） | 需要专家缓存的机器用不了 |
| 25 | 环境变量写进脚本了，profile 里却没有 | `TIER_ENV` 定义了却从没参与 `cfg["env"]` 组装 | 按档合并 `{**COMMON_ENV, **TIER_ENV.get(tier, {})}` |
| 26 | 日志说 worker 在 1–22，改了 `POOL_CORES` 也没变 | 日志是追加写的，`grep -m4` 读到上一次启动的行 | 看 `tail`；实际落点会打印 `your --pool-cores list` |
| 27 | 对照组和实验组只差噪声 | profile 里已有 `STRATA_POOL_CORES`，`env=""` 只是"不覆盖"不是"清空" | 用 `MIG_UNSET=<VAR>` 显式摘除 |
| 28 | 抬高 `--resident-budget-gib` 反而更慢 | 引擎判断页缓存留不住回来的专家，主动切成 `unbuffered` | 13 是共存点，别抬（见 4.4） |

---

## 8. 验证流程

改完配置必须走这几步，缺一步都可能把噪声当成果：

1. **重新生成 profile**：`python3 profiles/gen-profiles.py`，然后 `python3 -c` 打一遍五档的
   `kv / spec / pool`，确认值写进去了（踩坑 25 的教训：改了字典不等于改了 profile）。
2. **真实路径冒烟**：`bash scripts/serve-tier.sh 32k`，确认日志有
   `session is up (engine 0.1.77)` 和 `your --pool-cores list`，`/proc/<pid>/exe` 指向 0.1.77。
3. **交替 A/B 多轮**：`screen.py --tier 262k --rounds 4 --configs ...`，或手写 `battery-*.sh`。
4. **精度**：`bench-prec.py <tier>:<kv>` 应 10/10；5 针检索应 5/5；`ans_md5` 对比是否逐字相同。
5. **判断**：中位差异 ≥20% 且交替不交叉，才算真结果。

---

## 9. 禁止事项

- **不要**把 `.wslconfig` 的 `memory` 抬到 24 GB 以上。27 GB 那次直接 OOM 强制退出 + WSL 句柄损坏。
  （24 GB 也只多给 2 GB，而全常驻要 23–24 GB 可用，仍不够；Windows 侧还会掉到 7.4 GB。）
- **不要**抬 `--resident-budget-gib`（4.4）或加 `--expert-cache`（4.5），两条都实测反向。
- **不要**照抄别的引擎版本的 `--spec` / `--kv`，必须重测。
- **不要**只测一轮就下结论，尤其是 262K 和 512K 两档。
- **不要**把 `STRATA_PREFILL_CPU_SHARE_NT=32` 的历史收益算进当前配置（0.1.76 起无效）。
- **不要**手改 `profiles/run-*.json`；它是生成物。
- **不要**在文档里写网络环境类问题（下载被掐断、限速、502），那是本机噪声不是项目结论。

---

## 10. 文件职责

```
profiles/gen-profiles.py      生成五档 profile，唯一配置源头
profiles/run-*.json           生成物，含绝对路径，不入库
scripts/serve-tier.sh         统一启动入口
scripts/start-*.cmd           Windows 双击入口
scripts/setup-wsl.sh          装依赖 / CUDA / 源码 / 补丁 / 编译（0.1.76 起非必需）
scripts/prepare-models.sh     GGUF → trunk / IQ pack / 专家表 / DFlash2 包
scripts/setup-vision.sh       CPU 读图器 + mmproj
scripts/bench-tier.py         参数 A/B 基准
```

本地工作副本额外有：`bench-migrate.py`（主基准）、`bench-prec.py`（10 针）、
`bench-long.py` / `bench-steady.py`（口径对照）、`screen.py`（多配置交替）、`battery-*.sh`（可复现的测试矩阵）。
