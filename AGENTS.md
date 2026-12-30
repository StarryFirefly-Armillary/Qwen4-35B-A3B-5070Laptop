# AGENTS.md — 运维手册

给 agent 和未来的自己看的。`README.md` 讲"是什么、怎么装、能跑多快"；
这里讲**每个参数为什么是这个值、什么已经试过不行、改之前必须知道什么**。

改任何参数前先把第 3 节（测量方法论）读完。这台机器的噪声会骗人，历史上至少三次把噪声当成了优化。

---

## 0. 现状（2026-12-30）

引擎 **0.1.97**（App 0.2.45；0.2.43/0.2.44 的 0.1.95/0.1.96 是 Hy4.1/NemoChonk，q4_lite CUDA13 在 0.2.45 到
0.1.97；2026-12-30 从 0.1.94 升上来，见 4.23）；serve 层 **Control 0.1.98**（v0.2.46 官方预打包，见 4.23），**六档**。
更新准则（2026-12-17 用户定）：新引擎在本机实测**持平或有提升就默认升级**，不必逐次确认；只有回退才停。
2026-12-10 起改用**全池热晋**（见 4.12）：16.25 GiB 全专家常驻内存、弹性 KV、
`--expert-cache auto`，KV 五档统一 k8v4。0.1.79 起五档都开 `STRATA_QSA_K8V4_TC=1`，
近满预填充 32K +6.4~8%、128K +6.6%（4.14）。0.1.81 起六档都开 `STRATA_PF_MXFP8=1`
+ `STRATA_PF_OWN_CHUNK=1`（预填充 +8~9%）和 `STRATA_PREFILL_WARM=0`（启动跳过 26–70 s 预热）。
**0.1.89 起**六档都加 `STRATA_KV_AUTO_RESIDENT=0`（WSL 上 auto KV-spill 锁页失败，必须关，见 4.20 / 坑 #32）
并把 `--vram-reserve-mib` 512→544（保住 6144 预填充块，否则 262K 预填充掉 20%，坑 #33）。
**0.1.94 沿用同一套 profile 参数**，262K 冷启 ABBA decode +36~44%、预填充持平（见 4.21）。
**0.1.97 仍用同一套参数**（20 个 env 全在、`--help` 全认），262K 冷启 ABBA decode **+63%**（128.6 对 78.7）、
9.9K 预填充持平（2280 对 2305），auto 槽 **1747**（2.77 GiB）/ free 521 MiB，仍 2×6144（见 4.23）。
同日晚复测：六档全部正常起；`--spec`/`--draft-conf` 由 Control 自动注入 6 / 0.35（profile 不写），`--kv` 保持 k8v4；
512K 长 prompt 473,721 token 通过（见 4.23）。

| 档位 | 上下文 | KV | spec | 解码（7.5K prompt 中位） |
| --- | ---: | --- | ---: | ---: |
| 32K | 32,768 | k8v4 | 默认 6 | **136** |
| 64K | 65,536 | k8v4 | 默认 6 | **130** |
| 128K | 131,072 | k8v4 | 默认 6 | **130** |
| 262K | 262,144 | k8v4 | 默认 6 | **120** |
| 512K | 524,288 | k8v4 | 默认 6 | **105** |
| 1M | 1,048,576 | **q4_0 + 流式** | 默认 6 | **53**（26–64） |

`--spec` / `--draft-conf` 自 Control 0.1.98 起**不写在 profile 里**：`strata_control/drafting.py::apply` 按草稿器
自动注入（本卡 dflash2：`--spec 6 --draft-conf 0.35`），args 里写的会被覆盖；要改只能写 profile 顶层
`"user_args"`（2026-12-30 实测 spec4/spec8/conf0.55 均不优于默认，见 4.23）。

**1M 是第六档，2026-12-14 加的**，布局与前五档不同（4.15）：KV 5.63 GiB 锁在内存、`--kv-resident 20480`、
`--rope-scaling yarn --rope-scale 4`。短对话解码只有 26–64（中位 53），但 99.77 万 token 的 prompt 能一次读完，
预填充 868 tok/s、解码 41.3、10 针 10/10。**512K 档 2026-12-25 起改走流式 KV**（`--kv-resident 20480` + `STRATA_ARENA_PIN_GIB=10`），
48.3 万 token 通过（4.22）；旧的弹性 KV 上限约 30 万 token（4.15.2）。

64K 与 128K 在短对话下**同档**（2026-12-10 交替三轮复测，差 0.8%，见 3.1）；早先单轮给过
"64K 112.3 对 128K 128.3"，那个差值不成立。

（旧配置参考值：32K 110 / 64K 100 / 128K 95 / 262K 93 / 512K 58，是"部分常驻池"时代的
混合口径（各档 prompt 长度不同）；紧邻对照（同为 7.5K prompt / 200 token）下，旧 512K 是 37.7、
全池 104.9（+178%）。两组数字不是同一口径，别混用。）

**瓶颈**：专家权重虽然全在内存，但 8600 多个不在显存的专家仍由 16 个 E 核 CPU 现算。
32K 写 600 token 采样（1 s 间隔）：GPU 峰值 99% / 均值 82%，CPU 27–71% / 均值 64%——
GPU 先满、CPU 有富余但堵不住 GPU。参数层面能拿的已接近拿完，再往上只有换更小量化包
（会掉精度，已排除）或加内存/换卡。

---

## 1. 硬约束

| 项目 | 值 | 后果 |
| --- | ---: | --- |
| 物理内存 | 31.4 GB | 开机后 Windows 常驻约 7–10 GB |
| WSL 上限 | **26 GB**（`.wslconfig`） | WSL 内 `Mem` 约 25 GiB |
| 显存 | 8 GB（8151 MiB） | 全池模式五档加载后都剩 777–781 MiB（auto 铺到同一目标） |
| CPU | 8 P + 16 E，共 24 逻辑核，**无 SMT** | 无 AVX-512，只有 AVX2 |
| 磁盘 | C/D 同一块 NVMe | swap 与专家读抢同一块盘 |

三条由此推出的硬结论：

1. **"专家全常驻"现在是可行的，但内存必须给到 26 GB。** 全池固定占用约 20.2 GiB
   （16.25 GiB 专家 + 3.98 GiB 锁页 KV + 缓冲）。22 GB 能跑全池但没有余量开会话缓存，
   24 GB 仍差 44–70 MiB，26 GB 才两全（4.12）。**27 GB 曾导致系统 OOM、WSL 句柄损坏**
   （早期 22 GB 时代的实验），26 GB 是当前实测可用的上限，别再往上抬。
2. **pagefile 帮不到 WSL。** WSL 是硬顶虚拟机，Windows 的页面文件对它无效；而就算 Windows 换出成功，
   换页 I/O 也会和专家读抢同一块 NVMe，方向是负的。
3. **`--resident-budget-gib` 与 `--kv-resident` 都不要给。** 给了任意一个，引擎就退回
   "部分专家补集 + 其余读盘"并静默关闭 `--kv-grow`（4.12）。早期"抬预算会反向"的结论
   （4.4）说的是同一个机制，但当时没找到正确做法是"完全不给"。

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
KV   = {t: "k8v4" for t in TIERS}          # 五档统一；旧的按档 int8/q4_0 见 4.2（已作废）
SPEC = {"32k": "6", "64k": "6", "128k": "6", "262k": "6", "512k": "4"}
TIERS = {"32k": 32768, ...}                 # 只差上下文长度
TIER_ENV = {tier: {...}}   # 按档覆盖 COMMON_ENV，必须用 {**COMMON_ENV, **TIER_ENV.get(tier, {})} 合并
```

> 坑：`TIER_ENV` 曾经定义了却从没参与 `cfg["env"]` 组装，262K 的 `QSA_ROWS` 白跑了好几轮（踩坑 25）。

---

## 3. 测量方法论（先读，否则一切结论不可信）

### 3.1 噪声

- **同配置单次测量波动 ±15~25%**（512K 档测出过 28 和 78；32K 连跑四次的中位是
  138.4 / 121.5 / 129.1 / 123.0）。
- **解码波动大、预填充稳**：预填充同配置多轮落在 ±5~14%，解码能差一倍。
- **页缓存随会话变热**，同一配置连续测会单调上升（20 → 22 → 32 → 42），这是假趋势。
- **262K 有"低模式"**（解码 60 上下、预填充同步掉 5–8%）。一部分来自 P 核争抢（钉住池之后收敛到 92–94），
  一部分是整机干扰——**同轮预填充也掉**那种才是环境问题。
- **"某档突然更快"先查是不是单轮**（2026-12-10，64K 与 128K）：两档 profile 只差 `--max-context`，
  `--kv-grow` 弹性 KV 起 16384 cells，7.5K prompt 连起步区都没用完，**两档实际 KV 完全相同**；
  专家槽 1584 对 1523（−3.9%）也没落在命中率上（63.9–73.4% 对 64.4–73.2%）。
  交替三轮、每档 15 个样本：干净两轮 10 值中位 **64K 129.5 对 128K 130.5（差 0.8%）**，
  而早先单轮给过"64K 112.3 对 128K 128.3"——同一个 64K 在别处还测出过 131.2。
  **短对话口径下 64K 和 128K 是同一档，选 128K 不吃速度损失。**
  同一批里 128K 还有一轮整轮掉到 99.3（72.0/96.0/99.6/108.8/99.3），**命中率反而最高 80.5–84.9%**
  （其余轮 71–73%）、预填充正常——**命中率高不等于快**，别用它解释掉速。

### 3.2 规矩

1. **必须交替 A/B 多轮取中位**，单次比较没有判断力。
2. **单次差异 < 20% 一律当噪声**。
3. **对照组必须能摘掉被测变量本身**。profile 里可能已经写了某个环境变量，测试脚本的 `env=""`
   只是"不额外覆盖"，不是"清空"——用 `MIG_UNSET=<VAR>` 显式摘除。
   **反向也有坑**：变量若已经从 profile 里删掉，`MIG_UNSET` 就无事可做（"本来就没有"），
   对照组要用 `MIG_ENV=<VAR>=1` 显式设回去（4.13 里白跑过四臂）。参数同理：要真删 flag+值
   （`DROP=`），不能只写 `ADD=""`。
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
| `bench-turn.py` | 多轮体感：同会话逐轮追加（`mode=turn`）或 A→B→A 会话切换（`mode=switch`），量每轮 TTFT 与 `reused` 前缀 | 同上，另加 `mode` |
| `t-verify.py` | restore vs 全量重读的逐字比对（精度底线）；默认 strip，`FULL=1` 回传含 reasoning，`MODE=off` 关思考 | `ARM` `TIER` `DROP` `ADD` `MODE` `FULL` `MAXTOK` |

`MIG_ARGS` 只改**已有参数的值**（`--resident-budget-gib=15`），`MIG_ADD` 是追加新参数。

---

## 4. 五档参数的来源

只列**实测得出**的项，没有依据的不写。

### 4.1 `--max-context` 与 KV

**2026-12-10 起五档都不设 `--kv-resident`**，KV 走弹性（`--kv-grow`）：启动时只占 16384 cells，
随上下文增长从专家槽下方借显存。下表的 kv-resident 列是旧"部分常驻池"时代的用法，留作对照。

| 档 | max-context | 旧 kv-resident | 现 KV 总量（k8v4） | 加载后剩 |
| --- | ---: | ---: | ---: | ---: |
| 32K | 32,768 | 不设(=0) | 0.27 GiB | 781 MiB |
| 64K | 65,536 | 20,480 | 0.51 GiB | — |
| 128K | 131,072 | 20,480 | 1.00 GiB | — |
| 262K | 262,144 | 20,480 | 1.99 GiB | — |
| 512K | 524,288 | 32,768 | 3.98 GiB | — |

KV 总量取自启动日志 `elastic K/V: 16384 of N cells in VRAM (0.16 of X GiB)`。旧版的重要性在于：
给了 `--kv-resident` 或 `--resident-budget-gib` 任意一个，`--kv-grow` 就会被静默关掉（§4.12）。

512K 的 `--kv-resident` 从 20480 抬到 32768（q4_0 基座，23 万 token，两轮交替）。
**这段是"部分常驻池 + q4_0"时代的记录，现已整节废弃**（五档统一 k8v4 + 弹性 KV，见 §4.12）：

| kv-resident | 解码 | 预填充 | 显存余 |
| ---: | --- | ---: | ---: |
| 20480 | 33.2 / 34.7（中位 34.0） | 1401 | 1087 MiB |
| 32768（当时的选择） | 53.8 / 42.1（中位 48.0） | 1531 | 1019 MiB |
| 65536 | 59.3 / 44.9（中位 52.1） | 1536 | 837 MiB |

两对两胜，解码 +41%、预填充 +9%。65536 落在噪声内（基线自己就 47–62）且显存少 182 MiB，不取。

### 4.2 `--kv` 类型（随引擎反转，必须重测）

> **2026-12-10 已作废"按档分 KV 类型"的做法。** 下面整节是"部分常驻池 + `--kv-resident`"
> 时代的结论：主机锁页 KV 要 5.16 GiB，512K 只能砍到 q4_0 才放得下。
> 换成全池热晋后 k8v4 只要 3.98 GiB，省下的 1.18 GiB 正好让 16.25 GiB 全专家装得下，
> 且 Key 仍是 INT8、比 q4_0 更准。五档统一 k8v4 后 512K 从 37.7 → 104.9。见 4.12。
> 下文保留作为历史记录与"为什么要重测"的依据。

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

#### 4.2.1 全池之下 128K 的 int8 / k8v4 复测（2026-12-10）

上表 128K 那一行（int8 95.3 对 k8v4 90.4）是"部分常驻池"时代测的，全池改造后必须重测
（KV 占的 RAM 会直接决定还能装多少专家）。7.5K prompt、200 token、两轮交替：

| 轮 | int8 中位 | k8v4 中位 | 槽位 |
| --- | ---: | ---: | --- |
| 1 | 127.4（98.3 / 114.8 / 127.4 / 132.5 / 131.9） | **131.9** | 1499 对 1523 |
| 2 | 122.4（110.3 / 122.4 / 144.7 / 132.7 / 120.8） | 111.2 | 同上 |

**两轮方向相反，分辨不出差异**（第二轮末三臂整体在掉，机器在慢下来）。
128K 继续用 k8v4 的理由不是速度，而是三条可核实的：启动日志里 KV 总量从 **1.29 GiB**（int8，
`0.20 of 1.29 GiB`）降到 **1.00 GiB**（k8v4，`0.16 of 1.00 GiB`）——全池的 26 GB 框里这 0.29 GiB
是真金白银；专家槽 1523 对 1499（多 24 个）；五档统一少一个变动项。
**若将来在 128K 长上下文上发现 k8v4 变慢，回退 int8 的开关只有 `--kv` 一个值。**

### 4.3 `--spec`（三个引擎三个答案）

| 引擎 | 最优窗口 | 依据 |
| --- | ---: | --- |
| 0.1.73 | 2 | 32K 短 prompt：spec2 53.9 / spec4 45.9 / spec6 39.8 |
| 0.1.76 | 4 | 19K 针检索：spec4 96.2 / 113.2 |
| **0.1.77** | **6** | 26K 三轮交替（部分常驻池）：spec2 64.3 / spec4 91.5 / **spec6 99.3** / spec8 88.4。全池下 4/6/8 分辨不出，见 4.3.1 |

0.1.77 的 6 正好等于 8 GB Blackwell 的 `--draft-cap` 默认值。
**512K 例外**：四对四，spec4 中位 59.5、spec6 39.4 —— 那一档保留 4。

**换引擎后必须重测这一项，别照抄。**

#### 4.3.1 全池之下 `--spec` 复测（2026-12-10）

上表 0.1.77 那行（spec2 64.3 / spec4 91.5 / **spec6 99.3** / spec8 88.4，+26%）也是部分常驻池时代的
26K prompt 电池，全池后重测（7.5K prompt、200 token、两轮交替）：

| 轮 | spec 4 | spec 6（现行） | spec 8 |
| --- | ---: | ---: | ---: |
| 1 | 115.8 | **124.0** | 111.8 |
| 2 | 125.2 | 117.9 | **130.0** |
| 3（0.1.79 + TC，近满 26K，ABBA 两轮） | 134.2 / 54.1 | 126.3 / 83.8 | 82.5 / 78.1 |

**三次测量三种排序，spec 4/6/8 在这台机器上分辨不出**，旧的 +26% 不再复现（那时瓶颈在专家读盘，
草稿窗口越大越能吃满空闲）。第 3 次里 spec4 的第一臂 134.2 是全程最高、第二臂 54.1 是全程最低——
同一配置的两端就是噪声带本身。维持 6 的理由只剩两条：等于 8 GB Blackwell 的 `--draft-cap` 默认值，
以及没有证据支持改。**别再引用"spec6 比 spec4 快 26%"这个数字。**

### 4.4 `--resident-budget-gib`（**2026-12-10 起五档都不再设置**）

> 正确做法是**完全不给**这个参数，让引擎装 16.25 GiB 全专家常驻（见 4.12）。
> 下面这些数字仍然有效——它们说明的正是"给了预算之后无论怎么调都在部分池里打转"，
> 也是"抬预算会反向"的原因。留作历史依据。

| 档 | 旧预算（已废弃） |
| --- | ---: |
| 32K | 14.5 |
| 64K | 14 |
| 128K | 13 |
| 262K | 13 |
| 512K | 10.5 |

**262K 档 13 → 15/16 是反效果**（7 次交替，188,533 token）：

| budget | 预填充中位 | TTFT | 解码中位 |
| ---: | ---: | ---: | ---: |
| **13（当时的值）** | **1,970** | 95.6 s | **93.6** |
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

### 4.5 `--expert-cache`：现在全交给 `auto`（旧手调值见下，2026-12-10 起不再使用）

> **现行值是 `auto`**，加载后实测 1613 / 1584 / 1523 / 1403 / 1162 槽（32K→512K），
> 五档加载后 free 都是 777–781 MiB——引擎自己把余量铺到同一目标，比手调准。
> 下表是"部分常驻池 + 手工指定槽数"时代的数据，保留是因为第 5.8 节的零和结论依赖它。

| 档 | 旧槽位（已废弃） |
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

**（以下是显存专家槽的历史结论，与 4.10 的会话缓存无关）**
**只有 32K/64K 加专家槽有收益**。128K/512K 加了反而更差，因为那两档 KV 走流式、
显存余量只有 0.9–1.5 GB，加槽会挤掉预填充和验证缓冲。

**上限也试过，别加**：128K 从 1000 加到 1800，预填充 1718 → 921 tok/s；
32K/64K 加到 1950 直接触发 `requests may stall`，预填充掉到 935 / 1103。
日志里的"剩余显存"是预填充的预留，不是可用的。

### 4.6 `STRATA_PREFILL_LM_TOKENS=6144`（2026-12-10 从 16384 改回）

预填充大部分时间在等专家从 RAM/页缓存流进来。分层预填充把 prompt 切成"超级块"，
同一块里的 token 只需把用到的专家搬一次 —— 块越大重复搬运越少。

**旧池（部分常驻，3.2 GiB 专家走盘）上的最优点是 16384**，23 万 token 预填充：

| LM_TOKENS | 预填充（23 万 token） |
| ---: | ---: |
| 6144 | 1488 / 1548 |
| 8192 | 1565 / 1743 |
| 12288 | 1937 / 1949 |
| **16384（旧池最优）** | **2013 / 2044** |
| 24576 | 1774 |
| 32768 | 1987 |

再大回落（可能超级块与 prompt 长度除不尽、末块空转）。当时各档都受益：
32K +28%、64K +17%、128K +31%、262K +23%、512K +34%，**显存占用不变**，解码不受影响。

**2026-12-10 全池热晋之后这条反过来了，现行值是 6144。** 全池把显存余量压到 777–781 MiB，
16384 的大块会跟预填充暂存抢地方；而 6144 = `--prefill 2048` × 3，正好整数倍咬合：

| 档 | 16384 | **6144（现行）** |
| --- | ---: | ---: |
| 32K | 1830 | **2136** |
| 64K | 1646 | **2085** |
| 128K | 2149 | 1925（持平） |
| 262K | 1966 | **2116** |

所以这条参数**随"有无全池"反转**，和 `--spec` / `--kv` 一样属于"换模式必须重测"的项。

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
保留只为回滚兼容。不要把它的历史收益算进现在的配置。全池模式下这一项**连启用机会都没有**：
日志 `only 1.7 GiB of RAM is free (the share needs 0.27 GiB and 3.0 GiB left over)`，共享被直接跳过。

`STRATA_PF_FUSED=0` 是对的（打开后预填充 1421 → 1285–1324，慢 6–10%）。
不过它在 0.1.77 上是冗余的：融合 int8 提示内核只给 ≥80 SM 的卡，<80 SM 的 12.0 卡（点名 RTX 5070 48 SM）
本来保留 MMQ，因为融合在 20K prompt 上慢 4.7%。留着只是显式化。

### 4.9 32K 档的查表链，与已回退的 `--adapt-every 0`（2026-12-09 / 12-10）

**`--adapt-every 0` —— 已回退，五档现在统一 12/64/0.90。** 这条在 12-09 采纳过，12-10 撤回，两段数据都留着。

采纳时的依据（**同一个 5 针 prompt 反复跑**）：32K 的显存专家缓存是 1600/10240 = 15.6% 覆盖，
换专家的搬运比命中的收益贵：

| 电池 | base（12/64/0.90） | 关掉 | 变化 | 三轮落点 |
| --- | ---: | ---: | ---: | --- |
| 第一轮 3 轮 | 111.3（119.2/76.7/111.3） | **118.6**（120.1/118.6/117.6） | +6.6% | 关掉那臂更稳 |
| 复验 4 轮 | 110.65 | **116.35** | +5.2% | 113.9–122.6 对 102.9–120.6 |

档位越高越反过来，四次测量是一条单调曲线：**64K +1.3%（持平）、128K −5.9%、262K −7.0%**。
**回答指纹与 base 逐字相同**，因为静态缓存与换专家收敛到的是同一批专家。

撤回时的依据（`bench-mix.py`：同一服务连续发 5 个**不同主题**的 8K prompt）：

| 臂 | decode 命中率（5 个请求依次） | decode 中位（三次） |
| --- | --- | ---: |
| `--adapt-every 0` | 25.1 / 26.6 / 25.5 / 26.0 / 26.6，**平的不升** | 82.0（82.0 / 73.2 / 82.0） |
| `--adapt-every 12` | 39.9 → 60.7 → 68.5 → 72.7 → 76.0 | 85.6（85.6 / 86.7 / 81.5） |
| 64K 的 12 | 37.3 → 62.2 → 70.1 → 69.5 → 74.0 | 88.7（84.9 / 90.4 / 88.7） |

拆分确认过：命中率差距 **100% 来自 adapt-every**（adapt 12 + 保留 chain 4 → 命中 42→71、decode 85.6；
adapt 0 + 去掉 chain 4 → 命中 25% 不动、decode 85.7）。

**这就是 64K 反超 32K 的原因**：关掉换专家后缓存里留着一批没人用的专家不腾位置，命中率卡在 25%；
真实负载不是"同一个 prompt 反复跑"，所以静态缓存没有优势，只有代价。

**方法论教训（比这两个参数重要）**：单一 prompt 反复测会系统性高估"静态缓存"类优化。
`bench-migrate.py` 每次都发同一个 5 针 prompt，路由天然收敛，正好放大了 adapt-every 0 的好处。
判断这类参数必须用多主题混合负载。

`--adapt-swaps 64 --adapt-decay 0.90` 五档一致，没有分档。

**`--lookup-chain 4`**（保留）：在 MTP 草稿之后补最多 4 个继续它们的查表草稿，窗口最多长到 8（`--lookup-sizes` 默认）。

| 电池 | base | chain4 | 变化 | 落点 |
| --- | ---: | ---: | ---: | --- |
| 第一轮 3 轮 | 105.7（115.7/102.6/105.7） | **113.3**（124.3/105.7/113.3） | +7.2% | 区间有重叠 |
| 复验 3 轮 | 100.7（100.7/121.5/100.0） | **107.8**（109.0/107.4/107.8） | +7.1% | 三次 107.4–109.0 很紧 |

投机是精确的，指纹与 base 相同。**注意本机测试是检索型 prompt**（答案要从上下文里抄代号和数字），
查表草稿天然吃香；真实长文写作收益会小一些，但对改代码这类"大量原样复制"的场景仍然对得上。
在混合负载下它与 adapt-every 互不影响（85.6 对 85.7），保留它是为了改代码场景。

---

### 4.10 会话缓存：五档全部显式定值（2026-12-09，2026-12-10 补齐长档）

`--conversation-cache-mib` 不设时是"按空闲 RAM 自动判定"。2026-12-09 在本机 22 GB 框里判成**关闭**
（现在五档都显式定值，理由见 4.10.1）：

```
strata serve: conversation cache off: not enough free RAM to park conversations
```

这意味着**会话切走再切回要全量重读**。同会话逐轮追加不受影响（走主会话 checkpoint，
16K 对话第 2/3 轮 TTFT 只有 0.24/0.22 s），但 agent 多任务并行、切回旧对话时是全量。
16K 对话 A→B→A 的实测（strip reasoning 客户端，最坏情况）：

| 臂 | 第 1 轮 A | 第 2 轮 B | 第 3 轮切回 A |
| --- | ---: | ---: | ---: |
| 不开（默认） | 8.8 / 10.1 s | 7.5 / 7.5 s | **7.6 / 8.1 s**（reused=0） |
| `2048` | 9.9 / 8.3 s | 7.6 / 7.4 s | **0.40 / 0.47 s**（reused 15987） |
| `4096` | 10.9 / 10.5 s | 7.5 / 8.0 s | **0.37 / 0.33 s**（reused 15987） |

- 一个 16K 会话 park 约 **284 MB**、耗时 44–174 ms；切回 `restored 15987 tokens (checkpoint)` 只 22–35 ms。
- **稳态不受影响**：三臂的第 1 轮预填充 9.4 / 9.1 / 10.7 s 在噪声内，解码同在 100–109。
- 4096 与 2048 的切回差距（0.35 对 0.44 s）已在噪声内，取小的那个，省下的 RAM 留给页缓存。

**精度验证（这是底线，必须照这个方法做）**：同一份第 3 轮 prompt，一条走 restore、一条走全量重读，
比全文而不是比 tok/s。客户端**完整回传**（assistant 内容含 reasoning）时，四组全 `IDENTICAL`
（`be533a010250`/100 字，restore 与重读各跑两轮）。

客户端 **strip reasoning**（只回传 content）时会出现差异，但**这不是 restore 造成的**：
同一条重读路径跑两次也不一致（`5c3c6e68a573`/232 vs `f12221c4b10d`/145）。原因是 strip 掉 reasoning
后前缀短于引擎记录的序列，要 rewind 到 turn checkpoint，浮点路径每次都不同。
结论：**restore 比特等价的前提是前端原样回传 assistant 消息**；strip reasoning 的客户端本身
在 temperature=0 下就不可复现，与开不开缓存无关。

#### 4.10.1 长档补齐（2026-12-10）

本节早先写过"其他四档不开，因为 64K 会话 park 一次要 ~2.5 GB KV"——**这句是错的，已删**：
一个会话的 park 大小取决于**它实际走到多少 token**，与档位上限无关。16K 对话在五档 park
都是 283.5 MB（KV 类型同为 k8v4）。当时把"整档 KV 总量"（64K 0.51 GiB / 262K 1.99 GiB /
512K 3.98 GiB）当成了单个会话的 park 大小。

真正的坑是**自适应判定不稳定**：同一个 512K profile 两次启动给出不同结果——
`rd-512k.log` 那次 `conversation cache off`，另一轮 `sized from the free RAM: 1024 MiB`。
判定依赖启动瞬间的空闲内存，页缓存热不热都会影响。所以五档一律显式定值：

| 档 | 预算 | 16K 对话切回 TTFT（开 → 未开） |
| --- | ---: | --- |
| 32K | 2048 | 0.36–0.47 s → 7.6 s |
| 64K | 1024 | 0.42 s → 未测（自适应原本也是 1024） |
| 128K | 1024 | 0.31 s → 未测（自适应原本 1280） |
| 262K | 1024 | **0.25 s** → **6.60 s**（`reused=0`，三请求全量重读） |
| 512K | 1024 | 0.32 s → 未测（该轮自适应恰好给了 1024） |

四档 1024 的实测细节（各一次 A→B→A）：`parked 16001 tokens in 83–200 ms`，
第二次 park 后 `evictions=0`（两个快照都留住了），`restored ... (live) in 22.9–31.9 ms`；
同一 prompt 的预填充 6.27–6.91 s 与关缓存时 6.52–6.80 s 一致，**开缓存不拖慢稳态**；
三题 content md5 全部 `e3220366d5fb`（与 32K 逐字相同）。

容量分寸：1024 MiB 能容 2–3 个 16K 会话；**近满上下文的会话仍会 `skip parking`**
（262K 满上下文快照约 2 GiB、512K 约 4 GiB），日志 `snapshot 270 MiB exceeds available budget`
见过一次——那是"单份快照超预算"，不是配置错。

#### 4.10.2 客户端回传方式，决定多轮能不能复现

模板对每条 assistant 历史渲染的是

```
'<|im_start|>assistant\n' + ' thinking' + reasoning + '</think>' + content
```

其中 `reasoning` 只从消息的 `reasoning_content`（或 `reasoning`）字段取，**没有该字段就是空串**。
所以"只回传 content"时，模板写出的是一个**空 think 块**，比原始序列短掉整段 reasoning（16K 对话实测 29 token）——
引擎前缀对不上，退回 turn checkpoint、那几十个 token 重新 prefill，或者干脆全量重读。

16K 对话三方实测（第 3 轮的消息内容相同，只改 assistant 那条怎么带）：

| assistant 回传方式 | 第 3 轮 prompt | reused | 实际读 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 只 `content`（多数 agent 框架的默认） | 16022 | 15987 或 0 | 35 或 16022 | 思考变长：138 → 426 字；预算紧时正文写不出来 |
| `content` + `reasoning_content` 字段 | 16037 | **16016** | 21 | 与全量重读**逐字相同**（`f913bb5cdc85`/234） |
| 请求带 `reasoning_effort: "off"` | 16023 | **16001** | 22 | 输出本身没有 reasoning，天然对齐 |

**这里有个容易误判的地方（我自己先判错过一次）**：strip 造成的差异不是"浮点路径变了、贪心翻了 token"，
而是**思考长度变了**。同一个第 3 轮问题，正文都是 `雪松-4820`：

| 配置 | reused | reasoning | 正文 | `max_tokens=80` 时 |
| --- | ---: | ---: | --- | --- |
| 会话缓存开（2048），strip | 15987 | 138 字 | `雪松-4820` | 3/3 正常 |
| 会话缓存关，strip | 0（全量重读） | 426 字 | `雪松-4820` | 2/2 正文为空（被 80 token 吃掉） |

所以 strip 的真实代价是"同样的问题，思考长度不稳定（229 / 232 / 426 都出现过），短预算下会被截断"，
不是答案错。要消除它，只有让前缀与生成时一致。

三条可落地的做法，按推荐顺序：

1. **客户端把 reasoning 一起存、一起回传**（根治）。OpenAI 兼容层上就是多一个字段：
   `{"role":"assistant","content": c, "reasoning_content": r}`。模板认这个字段，前缀长度与生成时一致，
   而且 restore 与全量重读逐字相同。
2. **不需要思考链就关掉**：请求带 `reasoning_effort: "off"`，或 `chat_template_kwargs: {"enable_thinking": false}`。
   注意二者不能与 `high`/`low` 同时给（模板会直接 raise）。适合评测、回归这类要逐字复现的场合。
3. **必须 strip 时，接受"思考长度会变"**。`--conversation-cache-rewind-keep N` 只能做到
   "客户端少回传 ≤N 个 token 时不 park 这个会话"，避免不完整分支顶掉好快照；它不修复对齐。
   实测开了会话缓存（4.10）反而能让这一场景稳定：3/3 同一个 hash，思考也从 426 字收到 138 字。

不要用 `preserve_thinking=false` 来代替第 1 条：它会把最后一个 user turn 之前的历史 reasoning 全抹掉，
前缀反而更短，同样触发 rewind。

### 4.11 两个请求同时来时的实际行为（2026-12-09 实测）

`--serve` 默认是 *one sequence at a time behind a FIFO*，但 **FIFO 只约束解码序列，预填充是按 chunk 交错的**。
2K prompt + 200 token 输出，先做 warm-up 再测，三次：

| | 单个请求 | 两个同时提交 | 比值 |
| --- | ---: | ---: | ---: |
| 总墙钟（s） | 10.19 / 11.43 / 10.38 | 10.87 / 12.52 / 11.38 | **1.07 / 1.10 / 1.10** |

日志里那次三个 prompt 的预填充是 `9949 / 6433 / 5372 ms`，互相重叠；若真串行，第二步要等 9.9 s 之后才开始。
**解码那一步确实排队**：两个请求的墙钟是 5.96 和 11.36，第二个在对方解码时等待，但各自的 tok/s 不掉
（69.9 / 90.6 对单请求的 87.9）。

`--batch 2`（opt-in）在同一台机器上是负收益：

| 场景 | 默认 | `--batch 2` |
| --- | ---: | ---: |
| 2K prompt / 200 token，两个并发总墙钟 | 11.38 s | **18.44 s（−62%）** |
| 同上，两个请求各自 decode | 79.5 / 86.2 tok/s | **3.1 / 30.0 tok/s** |
| 8K prompt / 100 token，两个并发总墙钟 | 9.64 s | **23.51 s** |
| 单请求 8K 预填充 | 4.8 s | **15.5 s** |

原因是引擎日志写得很直白：`--batch 2` 给两个 slot session 各 0.36 GiB、共 0.73 GiB，
**显存专家槽从 1600 掉到 1471**（当时的 1600 还是手调值）；同时在那时的
`--resident-budget-gib 14.5` 下，预填充的 471 个借出槽 100% 走盘（`not enough RAM for them`），
并报 `requests may stall`。**这一条现在不重复测**：全池模式显存余量只有 781 MiB，
两个 slot session 会直接把它吃光，只会更差。GPU 与 CPU 本来就没有余量
（32K 600 token 采样：GPU 峰值 99% / 均值 82%，CPU 27–71% / 均值 64%，见 §0），
batch 只是把同一份算力切两半，还额外牺牲了显存缓存。

**结论：两个客户端同时用，保持默认配置就够了**，不要为"并发"加 `--batch`。
会话缓存（4.10）默认 4 个 slot，两人交替也够。

### 4.12 全池热晋：删掉 `--resident-budget-gib` 才是最大的一步（2026-12-10）

对照第三方仓库 `Sisyphbaous-DT-Project/qwen4-35b-a3b-8gb-vram-512k-146toks`
（MIT，RTX 4070 Laptop 8 GB + 32 GiB RAM / WSL2 26 GiB）发现的模式级差异。它用 Strata 0.1.73
+ 4 个源码 patch，patch 搬不过来，但下面这条是**纯参数**。

**问题**：我们五档全部给了正数 `--resident-budget-gib`，引擎因此走"部分专家补集"模式：

```
resident RAM: 11.95 GiB of experts in RAM, ...
3.2 GiB of experts read from the files       ← 剩余走盘
--kv-grow is off                             ← 弹性 KV 被静默关闭
```

`--kv-grow` 从加上那天起就没生效过——只要同时存在 `--kv-resident` 或正数预算，引擎就会打印
`--kv-grow is off`。**64K / 128K / 262K / 512K 四档全踩了这个坑。**

**做法**：删掉 `--resident-budget-gib` 和 `--kv-resident`，只留 `--ram-keep-gib 2`；
`--expert-cache` 改 `auto`；KV 五档统一 `k8v4`（Key 保 INT8、Value 旋转 Q4_0，816 B/cell）。
引擎随即进入全池模式：

```
loaded 16.25 GiB at 3.27 GiB/s                  ← 16.25 GiB 全专家常驻 RAM
expert arena read through the file cache        ← 零磁盘读
elastic K/V: 16384 of 131072 cells in VRAM      ← kv-grow 生效
PCIe share: start 0.20 from 16 pool workers     ← 异构分担解锁
expert cache 1602 slots / 653 MiB free
```

五档实测（5 个不同主题的 7.5K prompt，200 token 输出）：

| 档 | 旧（部分池） | 新（全池，当日单轮） | 提升 | 槽数 旧→新 |
| --- | ---: | ---: | ---: | --- |
| 32K | 107.7 | **136.1** | +26% | 1600 → 1613 |
| 64K | 103.0 | **112.3**（三轮 97.4 / 112.3 / 122.1） | +9% | 1600 → 1584 |
| 128K | 92.5 | **128.3** | +39% | 1000 → 1523 |
| 262K | 106.8 | **119.9** | +12% | 1400 → 1403 |
| 512K | 37.7 | **104.9** | **+178%** | 1000 → 1162 |

> 64K 与 128K 这两格的差（112.3 对 128.3）**是当日单轮噪声，不要引用**。2026-12-10 交替三轮复测：
> 干净两轮 10 值中位 64K 129.5 对 128K 130.5（差 0.8%）。两档 profile 只差 `--max-context`，
> 弹性 KV 让 7.5K prompt 的实际 KV 相同，槽 1584 对 1523 也没落在命中率上。64K 的 112.3 是整档低点
> （同一天另一轮给过 131.2）。两个档各自相对"部分池"的提升仍成立：64K +9~27%、128K +39~41%。

首个请求的命中率也从 34–42% 直接升到 **61–69%**（32K 68.7 / 64K 68.0 / 128K 65.0 / 262K 63.0 / 512K 60.9），
缓存一开始就是热的。

**精度**：关掉思考（`reasoning_effort: off`）后比 content 全文，四臂
（32K/512K × 旧/新）**9/9 md5 完全一致**。开着思考时 md5 有差异，但那是思考长度变化
（98 字 vs 137 字），答案本身全对——与 4.10.2 里"strip 让思考变长"同源，不是全池引入的。

**代价与内存门槛**：全池固定占用约 20.2 GiB（16.25 专家 + 3.98 锁页 KV + 缓冲）。

- 22 GB 的 WSL 里 32K 只剩 1.55 GiB，会话缓存 `skip parking`（need 196 MiB + 2560 MiB floor），
  切回 TTFT 退回 7.6 s。
- 24 GB 仍差 44–70 MiB（可用 2686–2712，需要 2756）。
- **26 GB 才两全**：`parked 7761 tokens in 82.1 ms`、切回 `restored 15987 tokens` 21.2 ms、
  TTFT 0.358 s。`memory` 只是上限，vmmem 涨到 20–22 GB 就停，不会占满。
- 代价之二：`CPU prefill share` 不启用（日志 `only 1.7 GiB of RAM is free`），
  但实测预填充反而更高（16384 → 6144 的分层块配合 `--prefill 2048` 三倍咬合）。

**不要做的事**：想靠降 `--vram-reserve-mib` 再换槽（5.8 已证显存零和）；
想关草稿头换槽（`--draft` 只有 `mtp|dflash2`，去掉会回落 MTP 多占 0.9 GiB）。

---

### 4.13 专家 arena 用大页：删掉 `STRATA_NO_ARENA_THP=1`（2026-12-10）

这条是早期加进 `COMMON_ENV` 的，**没留原因**。代价实测出来是：

| | 日志 | `AnonHugePages` |
| --- | --- | --- |
| 设 `STRATA_NO_ARENA_THP=1` | `transparent huge pages skipped` | **0 kB**（16.25 GiB 按 4 KB 页 ≈ 420 万个页） |
| 删掉它 | `transparent huge pages requested (MADV_HUGEPAGE)` | **16.4 GB / 20.2 GB RSS**（2 MiB 页 ≈ 8 千个） |

幅度：两轮独立测量，方向都为正，但都没超过本机噪声。

| 测量 | 关 → 开 | 判定 |
| --- | --- | --- |
| A/B/B/A 四块（机器当时处于低态，整体只有 89–97） | 89.0 → 97.6（**+9%**） | 四块同向 |
| A/B/A/B/A/B 六轮（机器已恢复，逐对比较抵消漂移） | +2.9% / +4.5% / +6.2%，中位 **+4.5%** | 三对全为正 |

同一配置连跑四次的 decode 中位是 138.4 / 121.5 / 129.1 / 123.0（**±15%**），所以单轮 +4.5%
证据强度不足。**采纳的理由是机制清楚（TLB 表项从 420 万降到 8 千）+ 零成本 + 不动数值**，
不是那百分之几。要引用数字就说"+2~9%，小于本机噪声"。

**精度**：`reasoning_effort: off` 比 content 全文，开/关两臂三题 md5 逐字相同
（`9464397ba0e7` / `d6ede16e445e` / `17ce0955fc85`）。页映射不参与计算，符合预期。

**注意**：`MIG_UNSET` 摘不掉它——变量一旦从 profile 里删除就"本来就没有"，
对照组必须用 `MIG_ENV=STRATA_NO_ARENA_THP=1` 显式设回去。我第一次就这么白跑了四臂。

### 4.14 `STRATA_QSA_K8V4_TC=1`：k8v4 的 prompt attention 走 INT8 tensor core（0.1.79，2026-12-13）

0.1.79 新增（`engine/src/kernels/cuda/qsa_prompt_attn.cu`，`#if STRATA_PA_SM80`）。
`k8v4_tc_enabled()` 默认 false，只有 `STRATA_QSA_K8V4_TC=1` 或总闸 `STRATA_Q4_ARCH=1` 才真；
`STRATA_EXACT` / `STRATA_QSA_K8V4_TC_EXACT=1` 强制回精确路径。

预填充（近满 prompt，每次独立启动，同一天交替）：

| 档 | 0.1.79 默认 | +TC |
| --- | ---: | ---: |
| 32K | 2055 / 2077 / 2124 / 2125 / 2128 / 2132 | 2210 / 2235 / 2273 / 2284 / 2294 / 2302 |
| 128K | 2178 / 2214 | 2309 / 2379 |

TTFT 同步下降：32K 12.4–12.5 s → 11.5–11.6 s，128K 47.2 / 46.5 s → 44.6 / 43.2 s。
32K **+6.4~8%**、128K **+6.6%**；8 个默认样本与 8 个 TC 样本**区间完全不重叠**。

**512K 没有对照**：只测了 TC 臂（prefill 1983，对 2026-12-10 的 1971 持平），没测同日默认臂，
所以不宣称收益。机制上那档的预填充由 KV 溢出与 PCIe 搬运主导，不是 attention。

**decode 不受影响**（只换 prompt 侧内核）。B 阶段 128K 近满：k8v4 88.0 / 81.8，同轮 int8
只有 57.4 / 52.1；但 prefill 反过来（int8 2479 / 2487 对 k8v4 2399 / 2401，−3.5%）。
净结果仍是 k8v4：decode 领先远大于让出的 3.5%。这是 0.1.79 下 `--kv` 的新结论，
12-10 那两次"int8 与 k8v4 方向相反"的测量可以作废。

**精度**：10 针 × 4 臂（默认 / TC 各两轮）content md5 全为 `ddfddfb3db07`、292 字、10/10。
但它带 EXACT 逃生口，说明 TC 不是 bit-exact；这份 md5 是 greedy + 该 prompt 的结果，
换材料要重验。

**顺带记下引擎升级本身**（0.1.77 → 0.1.79，App 0.2.30）：`STRATA_*` 唯一名字 1094 → 1113，
我们依赖的 18 个全部还在且计数一致；默认配置两版无差别（32K 短对话 107.0/91.8 对
109.1/91.8，近满 50.6/68.8 对 62.9/67.7，预填充 2125/2124 对 2128/2132），符合官方
"默认关新选项、速度 ±1%、输出逐 token 相同"。

0.1.79 另有 `STRATA_PREFILL_YIELD_TOKENS` / `--prefill-yield-tokens`，只在 `--serve --batch`
且旁边有 slot 在解码时生效——单 slot 用不上，别试。

### 4.15 1M 档：q4_0 + 流式 KV + yarn 4（2026-12-14）

#### 4.15.1 为什么不能沿用前五档的布局

模型训练上下文只有 **262,144**，引擎启动时直接告警：

```
strata generate: WARNING: --max-context 1048576 is past the model's trained context of 262144
and no rope scaling is active ... To extend the context: --rope-scaling yarn --rope-scale 4
```

所以 1M 档必须显式开 RoPE 缩放：`--rope-scaling yarn --rope-scale 4`（`--yarn-orig-ctx` 默认 262144）。
KV 是 post-RoPE 存的，**一次运行只能一种缩放**，不能中途改。

KV 总量按 8,152 B/cell 算：262K 档 1.99 GiB、512K 档 3.98 GiB、**1M 档 7.97 GiB**（k8v4）。
8 GB 卡装不下，所以 1M 只有两条路：

| 布局 | 结果 |
| --- | --- |
| `k8v4` + `--kv-grow` | 能启动，但 `--max-context 1M` 在启动时就预占约 1.5 GiB（≈KV 总量的 19%），专家槽 1403 → **680**；19.8 万 token 正常，**40.1 万报 `the K/V cannot grow to this prompt: no VRAM is left`** |
| `q4_0` + `--kv-resident 20480` | KV 5.63 GiB 锁内存、每层 20480 cells 常驻显存，槽 **867**；**99.77 万 token 通过** |

前五档启动余量（`expert cache auto` 报的 free）：32K 3.47 GiB / 262K 3.14 / 512K 2.76 / **1M 1.99**。
这就是"弹性能长"也救不了 1M 的原因——`--max-context` 越大，启动时预留越多。

#### 4.15.2 实测

| 场景 | prompt | 预填充 | TTFT | 解码 | 检索 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M 档，满额 | **997,760** | 868 tok/s | 1,150.2 s | **41.3 tok/s** | **10/10**（md5 `4ca851d5e463`） |
| 1M 档，40 万 | 395,664 | 1,109 tok/s | 356.9 s | 31.4 tok/s | 5/5 |
| 1M 档，短对话 7.5K×5 | 7.5K | 540 / 766 / 773 / 901 / 830 | — | 26.0 / 54.8 / 51.8 / 52.9 / 63.5 | 5/5 |
| 512K 档，上限附近 | 299,300 | 1,867 tok/s | 160.3 s | 70.1 tok/s | 10/10 |
| 512K 档，往上 | 483,328 | — | — | — | **失败**：`the K/V cannot grow to this prompt: no VRAM is left` |

流式 KV 的实际代价比预想小：解码时 `KV streaming: 90.14% of 1350520 block reads hit VRAM,
536.3 MiB read from RAM`——常驻的 20480 cells 覆盖了大部分访问，只有 536 MiB 真走内存。

**短对话慢一半**（53 对 130）有三个叠加原因，别只归给"KV 在内存里"：
1. `STRATA_QSA_K8V4_TC` 只对 **k8v4** 生效，q4_0 没有 tensor-core prompt 路径 → 预填充 2,000 → 900；
2. 专家槽 867（前五档 1162–1613），命中率 34–52%（短对话常态 71%）；
3. q4_0 的 KV 反量化本身比 k8v4 贵（12-13 的 128K 对照：k8v4 88.0 / 81.8 对 int8 57.4 / 52.1）。

**短上下文的输出没变**：正式 profile（q4_0 + 流式 + yarn 4）跑 25,880 token 的 10 针档案，
content md5 是 `ddfddfb3db07`、292 字、10/10——与 32K 档 k8v4 的基准**逐字相同**。
所以 1M 档只在长上下文付出代价，26K 以内答案与主力档一致（那一次 prefill 866、decode 57.2、
`97.37% of 1427550 block reads hit VRAM, 151.3 MiB read from RAM`）。

**显存余量**：1M 档加载后只有 489 MiB（低于 512 的 reserve），引擎每次请求都会打印
`below 512 MiB the driver can move GPU memory to system RAM` 的提醒。实测解码正常，没有触发回退；
要消掉这行可以把 `--vram-reserve-mib` 提到 640（代价约 12 个槽）。

**内存**：KV 5.63 GiB 是 `cudaHostRegister` 锁页（日志 `the host copy is pinned with cudaHostRegister`），
加上 16.25 GiB arena，启动后 `free` 只剩 3 GiB 左右。启动时见过一次
`the expert arena needs 18.25 GiB ... waiting up to 20 s`（上一个引擎还没退干净），随后正常通过。

#### 4.15.3 yarn 缩放对短上下文无损（2026-12-14）

同一份 10 针档案、25,880 token、32K 档，只差 rope 设置：

| 臂 | 预填充 | 解码 | 检索 | content md5 |
| --- | ---: | ---: | ---: | --- |
| 默认 | 2,307 | 143.1 | 10/10 | `ddfddfb3db07` |
| `--rope-scaling yarn --rope-scale 4` | 2,218 | 110.7 | 10/10 | **`ddfddfb3db07`（逐字相同）** |

机制上说得通：YaRN 的修正是按"位置 / 原始上下文"渐进打开的，26K 对 262K 只有 10%，
不足以改变 greedy 输出。**所以给 1M 档开 yarn 不会连累短对话**；反过来，短对话的绝对速度
差异（143 对 111）是本机解码噪声，不是 yarn 的代价。

#### 4.15.4 512K 档没加 yarn，理由是没测到失败

`262,144` 之上按定义就是外推，所以在 299,300 token 上做了对照：

| 臂 | 预填充 | 解码 | 检索 | md5 |
| --- | ---: | ---: | ---: | --- |
| 512K 默认（无缩放） | 1,867 | 70.1 | **10/10** | `30417c80abb6` |
| `--rope-scaling yarn --rope-scale 2` | 1,709 | 48.5 | **10/10** | `b260e7407cca` |

两臂都全中，**没有测到"不开缩放就检索失败"的证据**，所以 512K 保持原样（少一个变量、输出不变）。
真正的问题是容量不是缩放：48.3 万 token 时 KV 涨不进显存（见 4.15.2），这个档的可用区间
落在"刚过训练长度一点"的位置，rope 缩放还轮不到决定成败。**要用满 512K 以上，走 1M 档那套流式 KV。**

### 4.16 引擎 0.1.79 → 0.1.81（App 0.2.32，2026-12-16）：q4_lite 资产 + MXFP8 预填充

**资产坑（先看）**：0.2.32 同时有 `strata-engine-0.1.81-linux-x86_64-cuda-cuda13.tar.gz`（637 MB）
和 `strata-q4-lite-0.1.81-...tar.gz`（555.6 MB）。本模型/IQ4_XS pack 是 q4_lite 形状（GEMM 几何
H/FF = 2048/512），下载主 `strata-engine` 包启动即：
`strata generate: native experts: expert geometry is not whole blocks`，exit 1。
用 `strata-q4-lite` 包解压到 `/root/qwen4-engine/0.1.81/` 即正常（`engine-component.json`：
`id=strata-q4-lite, shape=q4_lite`，features 含 `strata_on_main/strata_q4s_tier/strata_spec_long_ctx`）。
0.1.79 目录保留可回滚（`STRATA_ENGINE` 或改 `gen-profiles.py`）。

**0.1.79 → 0.1.81 实测**（262K 档、同 profile、同 env；各轮重启后预热，speed.py 256-token decode
中位、pref2.py 9.9K token 中文 prompt 预填充）：
- decode：0.1.79 中位 112.9（111.8/110.4/113.9/113.8）；0.1.81 两轮中位 115.9 / 116.7
  （+2.5~4%，在噪声内）；prefill：0.1.79 2147.9 vs 0.1.81 2130.4（等价）。
- 同一 prompt 输出文本与 0.1.79 不完全逐字相同（槽数 1399 vs 1403，GPU 缓存里的专家集合不同，
  引擎明说缓存内 GPU 舍入与 CPU 略不同），不是异常。
- 0.1.81 默认在 sm_120 上开 11 个 Blackwell 开关（HC_UPMIX Q80_ROWS1 EXP_MODE SIDE_MIXER
  DEQUANT_SIDE QFUSE LFUSE PLE_COMPACT PLE_COPY_STREAM PREFILL_NVFP4 ADAPT_FETCH）。

**新开关 A/B（262K 档，重启 × 6~8 发）**：

| 候选 | 结果 | 结论 |
| --- | --- | --- |
| `STRATA_PF_MXFP8=1` + `STRATA_PF_OWN_CHUNK=1` | 预填充中位 ~2050~2080 → ~2219/2264 tok/s（+8~9%），decode 不变 | **采纳**（六档 COMMON_ENV） |
| `STRATA_PREFILL_WARM=0` | 跳过启动 GEMM 预热：总启动 80~94 s → ~64 s；前两次预填充 8.8/7.4 s（+3~5 s），第 3 次回到 4.3 s | **采纳** |
| `STRATA_SM120_UNMEASURED=1` | sm_120 开关 11 → 17 个（多 GRAPH_PRIO / LFUSE_PAIR / BATCH_SIDE_MIXER / BATCH_QSA_STREAM_OPT / BATCH_SLOT_RUNS / DF_PLE）；单流 decode 中位 110.5 → 107.5，prefill 中位 ~2050 → ~2040 | 不采纳（无收益，早前 32K 测亦仅 +0.5%） |
| `STRATA_PCIE_FAST_LINK=1` | 日志 `PCIe probe: 28.4 GB/s -> pcie_frac 1.00`；decode 中位 112 → 78 tok/s（−30%），prefill 2231/2300 | 不采纳（**有害**） |

**精度**：MXFP8/OWN_CHUNK 走的是 Blackwell 预填充路径，未单独做 md5/检索复验（只测速度）；
需要逐字复现时把这两个 env 删掉即可回 0.1.81 默认路径。WARM=0 只挪预热时机，不影响结果。

**未测**：47K+ 长对话、图片、1M 档在 0.1.81 下的复测（1M 只用新 COMMON_ENV 起一次确认能跑）。

### 4.17 引擎 0.1.81 → 0.1.83（App 0.2.33，2026-12-17）：实测持平，按更新准则默认升级

**0.2.33 的变化基本都在别的平台**：
- Qwen4-35B-A3B 在 AMD RDNA2/3/4 改跑主 `strata`（WMMA；prompt ×1.14~3.1，但 R9700 写作变慢属已知问题）；
- macOS / Pascal / Volta 的 DFlash2、DFlash2 进所有 Qwen4 草稿菜单、.strata 档草稿器目录修复；
- **RTX 30（20 GB+）** 默认开 `STRATA_RTX30_Q4_EXACT=1`（sm_86 bit-exact，写 +4~5%）；文档写明 RTX 40/50 无变化；
- CUDA GGUF 安装改用 calibrated STRP v1 专家顺序（我们 `expert-profile-iq4.bin` 头部本就是 `STRP` v1，
  早已生效，无迁移；24 GB 以下才见写的收益）；
- Windows 停服误报、Qwen4 0.1.83 与 0.1.81 输出"逐字相同"（官方 RTX 3090 上 128 token 固定设置）。
- 开关集合：0.1.83 有 1246 个唯名 vs 0.1.81 的 1205（+42 / −1：删 `STRATA_SH_STREAM`，我们未用）；
  **新增全部是 `STRATA_RTX30_*`、`STRATA_Q4S_I8_TC`、`STRATA_MMVQ_IL*`**；sm_120 默认 11 项加速开关不变。

**资产**：仍必须用 `strata-q4-lite-0.1.83-linux-x86_64-cuda-cuda13.tar.gz`（555.9 MB，SHA-256
`0246ef46…c6c927` 校验通过），解压到 `/root/qwen4-engine/0.1.83/`（`archs 75;86;89;120`, cuda 13.0）。
0.1.81 目录保留可回滚。

**0.1.81 → 0.1.83 实测（262K 档，同 profile/env，交替两轮，每轮重启后 8 发 256-token decode +
5~6 发 9.9K 中文预填充）**：

| 轮次 | 引擎 | decode 中位 (tok/s) | 9.9K 预填充中位 (tok/s) | 启动到 ready | 槽数 |
| --- | --- | ---: | ---: | ---: | ---: |
| r1 | 0.1.83 | 106.4 | ~2243 | 54 s | 1541 |
| r1 | 0.1.81 | 119.6 | ~2496 | 58 s | 1541 |
| r2 | 0.1.83 | 122.9 | ~2446 | 70 s | 1541 |
| r2 | 0.1.81 | 105.0 | ~2369 | 78 s | 1541 |

区间完全交叠，**无收益也无回退**；两版的 `pin by need 1574 ranges / 13.61 GiB`、MXFP8 active、
`prefill: CPU share` 日志一致。精度：固定 prompt 两版文本不同（356 vs 354 字），但同一 0.1.81 实例
连续两次同 prompt 也不相同（`c53d5f0b7c5a` vs `bdc711aa1463`，约 1~2 字差），来源是自适应轮换/缓存
舍入的非确定性，**不能归因版本**。

**结论**：按"持平或有提升默认升级"（用户 2026-12-17 指示）升为默认 0.1.83；六档 profile 重生成，
未改任何 env。后续升级只需看新增开关是否涉及 sm_120：全是其他架构的话直接同步版本号并跑一轮对照即可。

### 4.18 引擎 0.1.83 → 0.1.84（0.2.34，2026-12-21）：实测持平，按更新准则默认升级

**0.2.34 / 0.2.35 / 0.2.36 三点**（NVIDIA Qwen4 只动了 0.2.34 这一版）：
- **0.2.34**：Qwen4/Flash-Next 引擎升 0.1.84；AMD 全部 Qwen4 改跑主 `strata`（`strata-q4-lite` 在 AMD 退场，
  但 **NVIDIA/CUDA 仍发 `strata-q4-lite-0.1.84-linux-x86_64-cuda-cuda13.tar.gz`**）；官方称 RTX 5070 (Windows)
  Qwen4 Compact 与 0.2.33 logits **逐位相同**；RTX 5080/5090/PRO 6000 的 Compact 由 Control 开
  `STRATA_SM120_PERF`（**5070/5060/Laptop 不在此列**）；新增可选 `STRATA_REPEATABLE=1`（单聊固定同一输出：
  不在 GPU cache 的专家全走 CPU，`--pcie-frac 0`，官方称 RTX 5070 上几乎零成本）与
  `STRATA_KQP_CUDA_FAST=1`（Q2_K/Q3_K 专家 fused prompt kernels，我们用 IQ4_XS，不适用）。
- **0.2.35**：新模型 NemoChonk；Qwen4 只重建 AMD/Mac（0.1.85），**NVIDIA CUDA Qwen4 仍是 0.1.84**。
- **0.2.36（含 0.2.36.1）**：只更新 NemoChonk（0.1.87/0.1.88），其余引擎不变；Qwen4 无新包。

**资产**：`strata-q4-lite-0.1.84-linux-x86_64-cuda-cuda13.tar.gz`（562.5 MB，SHA-256
`3af144ef…a3163` 校验通过，release `v0.2.34`），解压到 `/root/qwen4-engine/0.1.84/`
（BUILD `archs 75;86;89;120`, cuda 13.0；id=strata-q4-lite, shape=q4_lite）。0.1.83 目录保留可回滚。
开关集合：0.1.84 有 1274 个 vs 0.1.83 的 1246（+28，零删）：全是 `STRATA_KQP_*`（CUDA/AMD/并行/B70 等）
与 `STRATA_REPEATABLE`；sm_120 默认 11 项不变（日志逐字一致）。

**0.1.83 → 0.1.84 实测（262K 档，同 profile/env，交替轮次，每轮重启后 8 发 256-token decode +
5~6 发 9.9K 中文预填充）**：

| 轮次 | 引擎 | decode 中位 (tok/s) | 9.9K 预填充中位 (tok/s) | 槽数 | 备注 |
| --- | --- | ---: | ---: | ---: | --- |
| r1 | 0.1.84 | 108.5 | ~2499 | 1532 | 当日第一轮（WSL 冷启后） |
| r1 | 0.1.83 | 121.6 | ~2204 | 1541 | |
| r2 | 0.1.84 | 124.3 | ~1200 | 1537 | 宿主换页，预填充回落到 2048 分块（见下） |
| r2 | 0.1.83 | 118.0 | ~1630 | n/a | 两版同处退化态 |
| r3 | 0.1.84 | ~93（WSL 重启后冷/换页） | ~2100（预热后） | n/a | 测完即停，未继续跑 |

r1 干净轮：decode 同档（108.5 对 121.6，±12% 轮间噪声），预填充 0.1.84 反而更高（~2499 对 ~2204，分块 4096 vs 6144）。
r2 起 Windows 空闲内存掉到 0.3–0.5 GB、`vmmemWSL` WS 5.3 GB / Private 32.6 GB（宿主换页），
引擎自动把 layer-major 超级块从 4096/6144 降到 2048（流式专家量 33.5 GB → 52.7 GB），两版预填充同步腰斩，
属整机环境干扰而非版本差异。**结论：持平（无回退）**，按 2026-12-17 更新准则升为默认 0.1.84，未改任何 env。

**新东西未测**：`STRATA_REPEATABLE=1`（可能消掉本机的输出非确定性，官方称近零成本；待单独 A/B）。

### 4.19 serve 层（Control）0.1.73 → 0.1.87（v0.2.36，2026-12-21）：官方预打包，替掉旧源码 checkout

**背景**：`qwen4-strata/terminal/serve/server.py` 是 2026-12-04 的 0.1.73 时代源码 checkout（带 3 个本地补丁：
`server.py` 两处 `q4_lite_draft_mode` 守卫、`drafting.py` 的 `q4_lite_draft_mode`、`dflash2_pack.py` 的 source 标签）。
0.2.35/0.2.36 没给 NVIDIA Qwen4 新引擎，但 **Control 从 0.1.73 走到 0.1.87**（工具调用解析修复、Anthropic/OpenAI 端点、
上下文超限处理、引擎修复等）。且 **`q4_lite_draft_mode` 已被上游合入**（`strata_control/drafting.py` +
`serve/server.py` 里原样存在），本地补丁不再需要。

**包**：`strata-control-0.1.87-linux-x86_64.tar.gz`（97 MB，v0.2.36，COMMIT `55396fb`，BUNDLE：`strata-control 0.1.87`、
内置 CPython 3.12.15 + jinja2/yaml/regex/psutil/requests/numpy/PIL），解压到 `/root/qwen4-control/0.1.87/`，
顶层即 `serve/`、`strata_control/`、`python/bin/python3`。**与引擎分开**：引擎仍是 `~/qwen4-engine/0.1.84/strata`。

**改动**：
- `qwen4-adapt/serve-tier.sh`：新增 `CTRL_ROOT="${STRATA_CONTROL_ROOT:-$HOME/qwen4-control/0.1.87}"`，
  用 `$CTRL_ROOT/python/bin/python3 -u $CTRL_ROOT/serve/server.py`，`PYTHONPATH="$CTRL_ROOT"`（不再激活 `qwen4-config/.venv`）；
  启动前等待循环的 pgrep 模式由 `terminal/serve/server.py` 改为 `serve/server.py`（新旧路径都匹配）。
- `qwen4-adapt/start-*.cmd`（7 个）与 `publish/scripts/start-*.cmd`：pkill 模式同样改为 `serve/server.py`。
- 旧 `$HOME/qwen4-strata` 原样保留，回滚：`STRATA_CONTROL_ROOT=$HOME/qwen4-strata bash serve-tier.sh 262k`。

**切换实测（262K 档，同日 12:52）**：启动 62 s 就绪（`experts loaded 16.25 GiB at 2.08 GiB/s`、1537 槽、
`pin by need 1570 ranges 13.61 GiB`、`elastic K/V 16384 of 262144`、`PCIe share 0.20`）；引擎 argv 与旧 serve 层**逐字相同**
（`--draft-conf 0.55 --spec 6 --suffix-draft 3 --lookup-max-t 8 --prefill 2048 --conversation-cache-mib 1024`）；
`/health` 200、Web 首页 200、`/v1/models` 200；`1+1 等于几？` 非流式 0.71 s 返回 `1 + 1 等于 2。`（34 completion token）；
流式与 `/v1/messages`（Anthropic）均 200；3 发 256-token decode **105.6 / 106.4 / 124.3 tok/s**（0.1.84 基线区间 108–130，同档）。

**注意**：`--mtp-draft-vocab` 仍指向 `/root/qwen4-strata/terminal/data/draft_vocab.bin`（profile/旧 drafting 默认路径，
文件仍在，内容未变）；如要彻底脱离旧 checkout，可改为 `$CTRL_ROOT/data/draft_vocab.bin`### 4.20 引擎 0.1.84 → 0.1.89（0.2.37）+ Control 0.1.87 → 0.1.92（0.2.40）（2026-12-23）：持平升级，带两个 WSL/分块补丁

**四个版本给的东西**（feed `v0.2.40/strata-feed.json` 的 `shape_engines` 才是权威：`q4_lite` 最新仍是 0.1.89）：
- **0.2.37**：Qwen4 大版本，引擎 **0.1.89**（`strata-q4-lite-0.1.89-linux-x86_64-cuda-cuda13.tar.gz`，
  585.7 MB，`v0.2.37`，sha256 `f047c852…8c0e` 与 feed 一致；BUILD.json `archs 75;86;89;120`, cuda 13.0,
  `verify_max_t 128`, `kqp_fix 1`）；Control 0.1.89。改：全池溢出/并发（`CpuMoeMissPool`、auto KV-spill、
  4 档 host pin ceiling）、per-arch 自动调优、<23 GB 独显 Vision 默认走 CPU（0 显存）、DFlash2+LOOK 等。
- **0.2.38**：Muse-Glimmer 1.5 30B + Control 0.1.90 + updater 修复 + Qwen4 思考→代码块修复（Control 侧），
  0.2.37 起 0.2.38 明确 "all existing engines untouched"（Qwen4 引擎未重建）。
- **0.2.39**：DeepSeek-V4.1-Flash-1214，引擎 0.1.91 只发给 `strata-engine`/`dsv41`/`glimmer`/`nemochonk`
  等形状，**没有 `strata-q4-lite-0.1.91`**（feed 里 q4_lite linux-x86_64-cuda-cuda13 仍指 0.1.89）；Control 0.1.91。
- **0.2.40**：DeepSeek 下载热修，Control **0.1.92**（`strata-control-0.1.92-linux-x86_64.tar.gz` 97,113,663 B，
  sha256 `bf4d707d…77c5`，COMMIT `715c2c3b`）；引擎仍 0.1.91（q4_lite 0.1.89 未动）。

**开关集合**：0.1.89 二进制 `STRATA_*` 唯一名 1469（0.1.84 是 1311，+158）；profile 里 19 个旧 env 逐个核对
**全部仍在**（YES）。启动日志多一行：`sm_120 BW_SMALL (Blackwell): 22 speed switches on by default
(STRATA_SM120_PERF=0 turns them off, as does STRATA_DEFAULTS=026; a switch you set is kept; ADAPT_FETCH is on
because this card has 16 GiB of memory or less, it does not give bit-for-bit the same text, STRATA_ADAPT_FETCH=0
turns it off)`，22 项：HC_UPMIX Q80_ROWS1 EXP_MODE SIDE_MIXER DEQUANT_SIDE QFUSE LFUSE PLE_COMPACT
PLE_COPY_STREAM PREFILL_NVFP4 KQP_CUDA KQP_CUDA_FAST HC_BF16TC K256_CPASYNC PF_GEMM_W8A8 PA_I8_TR DQ_FAST
NV8211 Q4_D_PDL SMALL_UNR DF_PLE ADAPT_FETCH。

**WSL 启动阻断（上游 issue #10942，仍 open）**：0.1.89 默认开 auto KV-spill，日志
`auto KV-spill: --kv-resident 16384 of 262144 cells (hot_expert_floor, 1 session, freed 1.87 GiB VRAM -> est.
368 -> 1545/10240 experts, 0.12 GiB host RAM lazy-pinned; STRATA_KV_AUTO_RESIDENT=0 disables)` →
`strata: KV streaming: the lazy host copy cannot pin 12.8 MiB more (to 16384 cells)` → `session_init failed`，
进程退出。根因在 `engine/src/core/layer.cpp` 的 `kv_lazy_register`：`cudaHostRegister(ptr, n,
cudaHostRegisterPortable | cudaHostRegisterMapped)` 之后要求 `cudaHostGetDevicePointer` 返回的地址**等于**
原指针；WSL2 下不满足。`STRATA_ARENA_PIN_GIB=14/去掉/清全部旧 env` 都一样（试过 89 / 89b 两次），
只能加 **`STRATA_KV_AUTO_RESIDENT=0`** 回落旧的 `--kv-grow` 弹性 KV 路径（issue 报告者同样结论）。
另保留已有 `STRATA_PF_FUSED=0`：0.1.89 + 8 GB 卡上 default fused 预填充会触发
`PLE rows' upload failed: an illegal memory access`（#9949，报告者复现）。

**第二条（分块阈值）**：只加 KV_AUTO_RESIDENT=0 时，262K `--expert-cache auto` 给 1522 槽（0.1.84 是 1537，
多出的 166 MiB draft head / 256 MiB 预留定价），首次请求后 free 423 MiB；引擎把预填充超级块从 6144 降到
4096（`layer-major ... 3 super-chunk(s) of up to 4096`, 19902 blobs / 33.9 GB streamed，对 0.1.84 的
2 块 / 13854 blobs / 23.6 GB），预填充 ~2000（−20%）。**`--vram-reserve-mib` 512 → 544** 后 auto 给
**1502 槽**、free **455 MiB**（0.1.84 是 439），重新拿到 2×6144（3 次实测都 2 块 13.8k blobs 23.5–23.7 GB）。
显式 `--expert-cache 1500` 等价（459 MiB、1500 槽）。两个方案 decode 都在同一档，选 544 是因为它保留
auto 对其它档的自适应。

**262K 档本机 A/B（Control 固定 0.1.92，每臂重启；`pref2.py` 4 发 9.9K 中文 prompt + `speed.py` 5 发
256-token decode；冷启第一发单列）**：

| 轮次 | 引擎/配置 | decode 中位 (tok/s) | 9.9K 预填充中位 (tok/s) | 槽 / 预填充分块 |
| --- | --- | ---: | ---: | --- |
| r1 | 0.1.84（auto） | 125.4（114.0/114.6/126.8/125.4/132.2） | 2547（2273/2610/2505/2588） | 1537 / 2×6144 |
| r1 | 0.1.89（1500 槽） | 120.0（118.5/129.5/120.0/134.4/119.7） | 2315（2098/2439/2571/2191） | 1500 / 2×6144 |
| r2 | 0.1.84（auto） | 120.1（104.3/110.0/120.1/120.3/122.6） | 2475（2033/2475/2494/2441） | 1537 / 2×6144 |
| r2 | 0.1.89（1500 槽） | 129.1（105.6/129.1/134.2/121.7/137.6） | 2287（2076/2272/2402/2302） | 1500 / 2×6144 |
| 冷启 | 0.1.89（544，auto 1502 槽） | 115.4（88.0/113.6/117.9/115.4/117.1） | 2426（2208/2431/2589/2421） | 1502 / 2×6144 |

（额外教训：`--expert-cache auto`+512 那组实测在宿主换页低态跑的——Windows free 295 MB、
`vmmemWSL` WS 17.8 GB / Private 32.7 GB——decode 68–92、预填充 2045–2209，不能用作对照；
`wsl --shutdown` 冷启后 89e 才得到上表"冷启"行。）

**结论**：decode 持平（0.1.89 120–129 vs 0.1.84 120–125）；预填充 0.1.89 低 3–7%（2290–2430 vs
2475–2550），在噪声带内（本箱单轮 decode ±50%、预填充 ±11–15%，历史标注"单次差异 <20% 一律当噪声"）。
按 2026-12-17 规则升默认。

**非 bit-exact 说明**：0.1.89 在 ≤16 GB 卡上默认带 `ADAPT_FETCH`（22 个 SM120_PERF 开关之一，官方注明不
bit-for-bit）。同 prompt 160-token（`reasoning_effort=off`）content md5：0.1.84 `a6cd029d2d77`（252 字）；
0.1.89 三次 `b2f9a22cc598`(260) / `753be7548df6`(252) / `cd680ff1db13`(260) —— 0.1.89 自己两次也不同
（本机原本就非确定），内容语义正常。要回近 bit-exact 可设 `STRATA_ADAPT_FETCH=0`（未测速度）。

**Serve 层**：`strata-control-0.1.92` 解压到 `/root/qwen4-control/0.1.92/`（自带 Python 3.12.15 + deps，
`bin/strata --version` → `strata 0.2.40 (build 0.1.92; ...)`）；`serve-tier.sh` 的 `CTRL_ROOT` 默认改 0.1.92，
`ENGINE` 检查目录改 0.1.89。0.1.87 目录保留，回滚 `STRATA_CONTROL_ROOT=$HOME/qwen4-control/0.1.87`
（引擎回滚 `STRATA_ENGINE=$HOME/qwen4-engine/0.1.84/strata` 并把 profile 的 exe/vision 指回 0.1.84）。
正式默认服务启动：ready ~30–45 s，1502 槽，`/v1/models` 200，短问答正常（`qa_check.py` wall 2.1 s）。

**未测**：其余五档只重生成 profile（统一 KV_AUTO_RESIDENT=0 + reserve 544 + 引擎 0.1.89），未逐档复测；
`STRATA_SM120_PERF=0`/`STRATA_DEFAULTS=026`、`--spec-long-ctx`、`--spec-min-p`、`--draft-cap`、
`STRATA_REPEATABLE=1` 未 A/B；1M 档 reserve 544 会少约 20 个槽（867→~847，未实测）。
**旧内容尚未改写的风险**：0.1.89 的默认开关里含 `ADAPT_FETCH`，以前"输出逐字一致"类结论只对当时的引擎成立。

### 4.21 引擎 0.1.89 → 0.1.94（0.2.41 的 0.1.93 + 0.2.42）+ Control 0.1.92 → 0.1.94（2026-12-25）：decode +36~44%，预填充持平

**版本**：
- **0.2.41**（12-23 20:07）：Qwen4 引擎 **0.1.93**（先修 0.2.37–0.2.40 卡在 0.1.89 的 feed 问题 #11057）；含
  6–16 GB 预填充崩溃修复（#10916/#11075/#11106）、笔记本 NVIDIA 混合 CPU+GPU decode +6~12%（#10852）、
  中速 PCIe +9.3%（#11104）、hybrid P+E static slices（#11117）、统一读盘启动约 −7 s（#11036）。
- **0.2.42**（12-24）：Qwen4 引擎 **0.1.94**、Control **0.1.94**（COMMIT `64056e7d`）；资产
  `strata-q4-lite-0.1.94-linux-x86_64-cuda-cuda13.tar.gz`（638.1 MB，sha256 `80857f30…a12c324`）与
  `strata-control-0.1.94-linux-x86_64.tar.gz`（97.2 MB，sha256 `15c8e34e…4c37f06`）。
  Qwen4 相关：Loop + DFlash-2 草稿 guard（#11245）、partial-layout expert slot restore（#11210）、
  `--vram-reserve-mib` 文档化（#11256）等。
- 兼容性：profile 的 20 个 env 在 0.1.94 二进制逐个存在；`--help` 仍认全部参数；`#10942` 仍 open（12-24 更新），
  WSL 继续 `STRATA_KV_AUTO_RESIDENT=0`；`--vram-reserve-mib 544` 保留。

**262K 冷启 ABBA**（Control 固定 0.1.94；每臂前 `wsl --shutdown`；`pref2.py` 4 发 9.9K prompt + `speed.py` 5 发
256-token + `qa_check.py`；冷启全部成功，ready 25–50 s）：

| 轮 | 引擎 | 槽 / idle free | 预填充超级块 | 9.9K 预填充（4 发，中位） | 256-token decode（5 发，中位） |
|---|---|---|---:|---:|---:|
| A1 | 0.1.89 | 1502 / 531 MiB（预填充前 375） | 2×6144 → 3×4096 | 1957（1960/1953/2053/1740） | 83.9（61.8/81.0/85.5/83.9/89.6） |
| B1 | 0.1.94 | 1510 / 613 MiB（457–581） | 2×6144 | 2342（2054/2356/2383/2329） | 121.2（91.0/116.2/121.4/121.2/125.7） |
| B2 | 0.1.94 | 1510 / 613 MiB | 2×6144 | 2371（988/2372/2429/2369，首发冷盘） | 115.5（87.7/120.8/114.8/121.1/115.5） |
| A2 | 0.1.89 | 1502 / 605 MiB | 2×6144 | 2371（2091/2438/2402/2340） | 84.9（71.6/82.3/84.9/88.3/92.7） |

**结论**：
- **decode：0.1.94 116–121 对 0.1.89 84–85，+36~44%（约 +40%）；四轮方向一致**。draft 接受率相近（~129–144/175–200），
  decode 提升来自单步/验证更快，不是多接受草稿。
- **预填充：健康态持平**（~2340–2370）。A1 发生在 ambient 显存多占 ~74 MiB 时：0.1.89 掉到 3×4096、~1957；
  A2 恢复 2×6144 后回到 ~2371。0.1.94 两轮均保持 613 MiB idle free / 457–581 预填充前，无退化。
- **显存余量**：0.1.94 同 544 reserve 下 auto 1510 槽（+8）、idle free 613 MiB（对 A2 605、A1 531）；自身开销比 0.1.89
  少约 82 MiB。未改 reserve（512 未在 0.1.94 重测）。
- `qa_check.py` 正常短问答（思考+正文）；本机 `temperature=0` 输出 md5 逐轮不同（0.1.89 与 0.1.94 都如此），
  未做逐字对比。

**Serve 层**：Control 0.1.94 自带 Python 3.12.15；`/health` 200、Web `/` 200（30,914 B）、`/v1/models` 200、
`/v1/chat/completions` stream 200（3 events/0.39 s）、`/v1/messages` 200（含 thinking + text“收到”，0.43 s）。
`serve-tier.sh` 默认 ENGINE/CTRL_ROOT 已改 0.1.94；旧 Control 0.1.92 与引擎 0.1.89 保留回滚。

**未测**：其余五档只重生成 profile（0.1.94 / KV_AUTO_RESIDENT=0 / reserve 544）；0.1.94 下未重测 `--spec`/`--kv`；
未测 0.1.94 去掉 `STRATA_KV_AUTO_RESIDENT=0` 是否可起（#10942 仍 open，沿用 0）。

### 4.22 512K 档改用流式 KV（`--kv-resident 20480`）+ arena 锁页降到 10 GiB（2026-12-25）：48.3 万 token 通过

**动机**：第三方参考仓库 512K 档用 `--kv k8v4 --kv-resident 20480`（不走 `--kv-grow`）在 4070 Laptop 上跑通
522,913 token、51 tok/s。我们 512K 档此前用弹性 `--kv-grow`，实测上限约 30 万 token（299,300 通过，483,328 报
`the K/V cannot grow to this prompt: no VRAM is left`）。

**改动**：
- `gen-profiles.py`：512K 档参数 `--kv-grow` → `--kv-resident 20480`（与 1M 档同一套流式 KV：整份 KV 锁在内存、
  每层 20480 cells 常驻显存）；其余参数不变（`--kv k8v4`、`--max-context 524288`、`--spec 4`、reserve 544）。
- `TIER_ENV["512k"] = {"STRATA_ARENA_PIN_GIB": "10"}`：流式 KV 在启动时用 `cudaHostRegister` 锁 3.98 GiB host KV，
  与专家 arena 共享锁页额度。首次用公共值 14 启动失败：日志 `pin by need: 852 ranges registered (12772 MiB ...), the driver
  refused the next one` → `expert cache auto: 0.00 GiB free -> 0 slots` → `the embedding buffer failed`。
  降到 10 后 arena 锁满 10.00 GiB（`583 ranges registered 10237 MiB, cap 10.0 GiB`）、总锁页 13.98 GiB，正常启动。

**实测**（0.1.94 + Control 0.1.94，不同 WSL 会话冷启两次，均 45 s 就绪）：
- 启动：`KV streaming: 20480 of 524288 cells per QSA layer in VRAM, the K/V in 3.98 GiB of pinned RAM`，
  `expert cache 1269 slots, 2.01 GiB of VRAM`，`609 MiB of VRAM free with everything loaded`。
- 短对话（9.9K prompt ×4 / 256-token ×5）：预填充中位 1683 tok/s、decode 中位 117.9 tok/s
  （83.6/111.5/118.3/117.9/121.2）；短会话 decode 专家命中率 76.6%，KV 块读 99.86% 命中显存。
- **长上下文**：prompt 483,161 tokens（763,184 字符中文长文）通过：`layer-major (layers 0..40): 483156 tokens in
  79 super-chunk(s) of up to 6144 (463 MiB VRAM free before), 551261 expert blobs streamed (939.3 GB), 34287 resident,
  38095 groups (38095 on the FP16 path, 0 fused)`；预填充 **1792.0 tok/s**，TTFT **269.6 s**，decode **61.2 tok/s**
  （48 token），`finish=length`，正文正确总结了一致性哈希/副本/纠删码/LSM 主题；KV streaming 80.40% 块读命中显存
  （251.4 MiB 走 RAM），decode 命中率 60.0%。
- **代价/风险**：483K 时 WSL 已用 25.9 / 26 GB（avail ~150 MB，swap 用约 0.3 GB），vmmemWSL Private 32.8 GB / WS 16.95 GB，
  Windows free 约 0.4 GB；测试通过未崩，但接近上限时不要同时开重内存程序。512K 档池仍用默认布局
  （不加 `STRATA_POOL_CORES`，旧结论：512K 池放 E 核无差）。

**未测**：500K+（524,288 满额）未测；>262,144 原生训练上下文的质量未用检索题验证（旧档也无 yarn，299K 时 10/10）；
短对话速度只测一次会话（5 发），未与旧 512K 弹性配置做当轮 AB（旧短对话 105±，新 117.9 在区间内）；其余五档未动。

### 4.23 引擎 0.1.94 → 0.1.97（v0.2.45）+ Control 0.1.94 → 0.1.98（v0.2.46）（2026-12-30）：262K decode +63%，预填充持平

**版本链**：
- **v0.2.43**（12-25，引擎 0.1.95）：Hy4.1-Flash GGUF 引擎换新，Qwen4 族未动。
- **v0.2.44**（12-25，引擎 0.1.96）：NemoChonk 大改；CUDA 侧发布 super-batch 长 prompt 预填充（8 GB 卡 60K +60%，
  RTX 4090 +31%）与 decode/专家缓存管理（常量时间淘汰、融合混合精度投影、批 GPU token 过滤、pinned host buffer 等）。
- **v0.2.45**（12-29，引擎 0.1.97）：Qwen4 大规模测速表（RTX 4090 128K 生成 +77%、8K/64K/128K 预填充 +13~24%）；
  **q4_lite CUDA13 从 0.1.94 跳到 0.1.97**（0.1.95/0.1.96 不发 q4_lite CUDA 包），资产 839,840,232 B，
  sha256 `b05784a8328cbe0921af430a30e5d5912e0f54877ea9f1feff153fc577f57fce`。
- **v0.2.46**（12-29 20:15，Control 0.1.98，COMMIT `d339af10…`）：NVIDIA CUDA 引擎沿用 0.1.97（feed 未重建），
  0.1.98 只重建 Linux AMD / macOS / Windows AMD；对 Qwen4 的修复是 AMD RDNA4 非有限输出、Mac 24–32 GB 启动崩溃、
  混合精度 BF16 Engram 头计数（Control 侧）、Dynamic v3.5 下载 pin 等，**NVIDIA CUDA 无 0.1.98 专属改动**。
  Control 0.1.98 资产 97,393,274 B，sha256 `30abf11c5e81b180e527f59200f690856aded0c34424aad38ad275dfe5c04f3e`。

**兼容性**：0.1.97 二进制有 1691 个 `STRATA_*` 名字（0.1.94 1456）；profile 的 20 个 env 全部存在；
`--help` 认可全部 23 个可见参数（`--adapt-swaps` / `--adapt-decay` 仍是隐藏参数但在二进制里）。
`STRATA_KV_AUTO_RESIDENT=0` 仍保留（#10942 未验证是否修复）；`--vram-reserve-mib 544`、512K 档 `STRATA_ARENA_PIN_GIB=10` 不变。

**262K 冷启 ABBA**（Control 固定 0.1.98；每臂前 `wsl --shutdown`；`pref2.py` 4 发 9.9K prompt + `speed.py` 5 发 256-token）：

| 轮 | 引擎 | 槽 / idle free | 预填充块 | 9.9K 预填充（4 发） | 256-token decode（5 发） |
|---|---|---|---:|---:|---:|
| A1 | 0.1.94 | 1510 / 613 MiB | 2×6144 | 中位 2278（1985/2267/2372/2289） | 中位 82.7（70.9/84.6/80.6/90.7/82.7） |
| B1 | 0.1.97 | 1747 / 521 MiB | 2×6144 | 中位 2270（2304/2323/2237/2175） | 中位 130.2（123.3/130.2/136.5/137.3/122.8） |
| B2 | 0.1.97 | 1747 / 521 MiB | 2×6144 | 中位 2287（2388/2313/2261/2229） | 中位 127.0（109.6/124.3/127.0/132.8/130.7） |
| A2 | 0.1.94 | 1510 / 613 MiB | 2×6144 | 中位 2322（2028/2374/2350/2294） | 中位 74.7（68.0/70.2/74.7/80.7/89.6） |

- **decode：0.1.97 中位 127.0–130.2 对 0.1.94 74.7–82.7，+63%（两轮方向一致，差值远超 ±25% 噪声）**。
- **预填充：持平**（中位 2270–2287 对 2278–2322，约 −1%）；加载后 1747 槽（2.77 GiB，0.1.94 1510 / 2.40 GiB），
  idle free 521 MiB（0.1.94 613）；预填充前日志 `465 MiB VRAM free before`、9932 tokens 分 2 个 6144 超级块，
  `elastic K/V: 16384 of 262144 cells` 路径不变。启动日志新增 `switches=STRATA_HC_UPMIX=1,STRATA_Q80_ROWS1=1,...`。
- 启动 40–55 s 就绪；冒烟 `/health` 200、Web `/` 200、`/v1/models` 200、流式 200（3 events）、`/v1/messages` 200（"收到"）；
  262K 默认 `qa_check.py` 正常（1.8 s、md5 `a250538daafc` 与历史不同属本机非确定）。

**512K 档兼容**：0.1.97 + Control 0.1.98 用流式 KV（`--kv-resident 20480`）+ `STRATA_ARENA_PIN_GIB=10` 启动通过：
`expert cache 1560 slots, 2.48 GiB`（0.1.94 为 1269 / 2.01 GiB）、`free 609 MiB`、`KV streaming: 20480 of 524288 cells...
3.98 GiB pinned RAM`；就绪约 85 s（比 0.1.94 的 45 s 慢，原因未查）。未在 0.1.97 上复测 483K 长 prompt；
短会话仅冒烟（首发预填充 284 tok/s 为冷页缓存，第二发 1270；decode 56–89，波动大，不用于比较）。

**复测（2026-12-30 晚，Control 固定 0.1.98）**：

- **`--spec` / `--draft-conf` 的真相**：Control 0.1.98 的 `strata_control/drafting.py::apply` 会按草稿器重写这两个参数
  （dflash2 在本卡注入 `--spec 6 --draft-conf 0.35`），profile `args` 里原来写的 `--spec 6 --draft-conf 0.55` 都不生效；
  只有 profile 顶层 `"user_args": [...]` 里的 `--spec` / `--draft-conf` 会被 `user_args.capture/merge` 保留。引擎启动行只打印最终值
  （`--spec 6 --draft-conf 0.35`），server.log 有 `[strata] drafting: DFlash2 alone (--draft dflash2, --draft-conf 0.35)`；
  args 里写的值与注入值不同时还会打印 `note: config args has --spec X, overridden to --spec Y`。已从本地/publish 的
  `gen-profiles.py` 删掉这两个参数，六档由 Control 自动注入；要改只能写 `user_args`。
- **`user_args` 钉值实测**（262K，3 个解码 prompt 256/512/448 token 取均值 + 2 发 9.9K 预填充（第二发换前缀避会话缓存），
  每臂 2 次冷启交替；同配置两轮差 ~4%）：

| 臂（user_args） | 实际参数 | decode 两轮 | 均值 | accept | 9.9K 预填充 |
|---|---|---:|---:|---:|---:|
| 默认（空） | spec 6 / conf 0.35 | 116.2 / 121.0 | **118.6** | 0.57 | 2515 / 2441 |
| `--spec 4` | 4 / 0.35 | 112.3 / 115.9 | 114.1（−4%） | 0.56 | 2474 / 2485 |
| `--spec 8` | 8 / 0.35 | 112.1 / 125.1 | 118.6（0%） | 0.59 | 2456 / 2487 |
| `--draft-conf 0.55` | 6 / 0.55 | 109.8 / 116.3 | 113.0（−5%） | 0.71 | 2492 / 2399 |
| `--spec 4 --draft-conf 0.55` | 4 / 0.55 | 113.0 / 104.5 | 108.8（−8%） | 0.69 | 2472 / 2418 |

  → 保持服务端默认 **6 / 0.35**，六档都不 pin（conf 0.55 把 accept 从 0.57 拉到 0.71 但更慢：置信阈值放低后窗口被切短）。
  同批冷启日志统一给 1802 槽 / 609 MiB（上表 ABBA 那次的 1747 / 521 是当时桌面侧显存基线不同）。
- **`--kv` 复测**（不涉及重写，profile 改了就生效）：k8v4 保持。q4_0 三个冷启 decode 均值 132.3 / 81.3 / 121.1（含一发 47.0 异常，
  波动大、无一致收益），9.9K 预填充 1997–2295 对 k8v4 2441–2534（−10~15%），且没有 TC prompt 路径；
  fp8 预填充 1813（−20%）。槽：k8v4 1802 / q4_0 1826 / fp8 1777（free 609–611）。
- **去掉 `STRATA_KV_AUTO_RESIDENT=0`**：0.1.97 能启动（43 s），但日志先报
  `KV streaming: the lazy host copy cannot pin 12.8 MiB more (to 16384 cells)` 再
  `lazy host pin failed; retrying eager full host pin (0.20 GiB)`；槽 1821 / 611、decode 129.0、预填充 2354（与保留组无异）。
  保留该 env（干净启动，不走回退）。
- **其余五档冷启 @0.1.97**（单次冷启、3 发 256-token decode 含冷首发 / 1 发 9.9K 预填充；只作启动可用性与量级参考）：
  32K 49 s / 2012 槽 / free 613 / decode 108.8–131.8 / 预填充 2394；64K 43 s / 1981 / 613 / 117.4–139.8 / 2318；
  128K 43 s / 1922 / 613 / 119.5–139.2 / 2364；512K 85–110 s / 1560 / 609 / 38.5–91.5 / 674；
  1M 68 s / 1109 / 603 / 11.7–25.1 / 320（q4_0 无 TC + 冷页缓存）。六档全部正常起。
- **512K 引擎 ABBA（0.1.97 vs 0.1.94，Control 固定 0.1.98）**：warmup + 5 发 256-token decode + 4 发 9.9K（首发冷题，后三发被会话缓存
  命中只预热，不比较）。decode 中位 0.1.97 **106.3 / 101.4** 对 0.1.94 **111.4 / 115.5**（约 −7%，两轮同向）；首个 9.9K 预填充
  1061 / 1026 对 978 / 1236（持平）；槽 1560 对 1269，free 都 609。**结论：512K 档在 0.1.97 没有大回归**；
  单发测到的 674 tok/s / 65 tok/s 是冷页缓存首发的效应。
- **512K 长 prompt @0.1.97**：760,000 字符 = **473,721 token 通过**：预填充 1555.5 tok/s、TTFT 305.3 s、decode 34.3（16 token 单发）；
  850,000 字符（约 53.1 万 token）返回 400（超 524,288 上限）。本机这套中文模板约 **1.60 字符/token**（非 1.78）。
  与 0.1.94 的 483,161 / 1792 / 269.6 s / 61.2 是不同 prompt 长度、不同输出长度且未做同轮 AB，不能直接当回退。
- **未测**：0.1.97 新默认 `STRATA_*` 开关未逐项 A/B；1M 未跑长 prompt 也未与旧引擎同轮 AB；各档未做 0.1.97 近满上下文；
  512K/1M 现在实际也是默认 spec 6（profile 原先写的 4 从未生效），未单独测其 spec；`user_args` pin kv/spec 对 512K 未测。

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
| #8860（8-PR 合并栈，98 文件） | 最高 +30.6% | **已 CLOSED**（未合并，被 #9141 取代） | 不作数，看 #9141 |
| **#9141**（144 文件 +26909/−4750） | 单流解码 +24~31%（0-ULP 比特恒等） | `MERGEABLE / UNSTABLE`、无 review、**未合并**；`STRATA_CUDA_STACK_BYTES` 等开关 0.1.77 里 grep 不到 | ★ 唯一真台阶，等它进 main 再重编，别自编 |

> 0.1.77 与 0.1.76 的 `STRATA_*` 开关名 **1081 个完全一致，零新增零删除**；
> 0.1.79 是 1094 → 1113（+19，见 4.14）。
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
| 关视觉换更大缓存 | 128K 1000 → 1500 槽：40.7 → 58.6 | **已失效**：2026-12-10 实测 `--expert-cache auto` 下开/关 `--vision` 都是 1523 槽（视觉塔在 CPU） |

### 5.4 2026-12-09 第二轮：按上游 5060 Laptop 报告复刻的参数（全部否决）

来源：PR #8953（RTX 5060 Laptop 8 GB / sm_120 / UD-IQ4_XS）。同款 8 GB 卡 + 更弱 CPU，它 128K 报 114 t/s，
我们 95——照它的配置逐条复刻，结果一条都没兑现。全部交替多轮、臂内回答指纹一致（除注明）。

| 项 | 实测（交替多轮，中位） | 判定 |
| --- | --- | --- |
| `--pcie-frac` 显式值（32K） | base(自动) 102.0 / 0.40 102.0 / 0.55 92.9 / 0.80 106.6，区间全重叠；四臂 md5 相同 | 否，引擎的自动份额已经够准 |
| `--prefill 4096`（128K，4 轮复验） | base 90.15（86.3/98.0/88.3/92.0）对 4096 85.8（94.4/89.8/81.8/73.2），−4.8%；预填充 2428→2534 **+4.3%** | 否：拿 4% 预填充换 5% 解码，不划算 |
| `--prefill 4096`（32K / 262K，2 轮） | 32K 111.5 对 114.4（噪声），预填充 1865→1737 **−7%**；262K 79.4 对 73.6，预填充 −4% | 否，短档还倒赔预填充 |
| `--prefill 3072`（128K） | 75.6 对 77.8，预填充 2400→2448 | 噪声 |
| `--spec 8 --draft-cap 8 --draft-conf 0.35`（32K） | base 104.7 / 98.0 / 107.6 / 99.2（四臂） | 否，全在 ±5% 内；5060 的窗宽优势在这台机器上不存在 |
| `--adapt-every 2 --adapt-swaps 192 --adapt-decay 0.92`（32K） | 72.7 对 111.3（**−34.7%**），三次 71.9–78.8 | 否，忙碌曲线在 15.6% 覆盖下纯亏；反过来"关掉"也已在混合负载下回退，见 4.9 / 5.6 |
| `--kv fp16`（32K / 64K） | 32K 预填充 **1689 → 790（−53%）**、解码 95.6 对 101.8；64K 预填充 1852 → 1408（−24%）、解码 104.8 对 96.6 | 否，KV 写入带宽翻倍，预填充吃不消；解码差在噪声内 |

`--prefill 4096` 那 4% 预填充是有代价的：默认 `STRATA_PREFILL_CPU_SHARE_MAX=3072`，**块 ≥3072 就关掉
CPU 预填充共享**，且借出槽从 533 涨到 ~1066（`0/533` 本来就没命中）。所以只在"预填充权重更高"的场合
才值得单独为某档打开，稳态解码不要动。

两个顺手查清的事实：

- **`STRATA_QSA_STAGE_REUSE=1` 在 0.1.77 与 0.1.79 里都不存在**（逐字节 count 为 0，已从 profile 删除），
  一直在空转。它是 issue #8802 的开关名，而 #8802 是第三方补丁（RTX 4070 Laptop 8 GB + WSL2 同款机器，
  16K 预填充 −21% 时间、512K 的 KV PCIe 搬运 −66%，输出逐字相同），**未合上游**。留着这条 env 只为
  将来打那个补丁时能直接生效。
- **`STRATA_PF_FUSED=0` 是冗余**：官方说 ≥80 SM 才走融合 int8 提示内核，<80 SM 的 12.0 卡（点名 RTX 5070
  48 SM）本来保留 MMQ，因为融合在 20K prompt 上慢 4.7%。所以 #8953 里"≥3072 走融合内核"的说法对这台机器
  不成立，`--prefill 4096` 的理由只剩"减少 chunk 边界"。

### 5.5 2026-12-09 第三轮：缩池核数（想降 worker，否决）

上游文档那句 *"On CPUs with efficiency cores, fewer can be faster"* 有个前提：worker 压在 P 核上互相抢
L2 才会慢。**`--pool-workers` 在 0.1.77 里是存在的**——二进制里能 grep 到这个字符串，只是不写进 `--help`；
池相关的环境变量仍然只有 `STRATA_POOL_{CORES,DEP,SPIN_US,STATIC,TRACE,UMWAIT}`。
（早先这里写过"0.1.77 没有这个参数"，是错的，已改。）所以"降 worker"有两条路：缩 `STRATA_POOL_CORES`
的区间，或直接给 `--pool-workers N`。

本机验证过的方向是**不要降**：池已经一对一铺满 16 个 E 核；照别人（8 个 E 核）的配方给
`--pool-workers 6`，四个参数同开时 109.4 对 136（约 −20%，这一臂没有单独隔离 worker 变量）。

32K 档交替两轮（26K prompt，三臂 md5 全为 `acc64746dfad`/131 字，确认只挪线程不改数值）：

| 池核 | worker | decode（两轮） | 中位 | 判定 |
| --- | ---: | --- | ---: | --- |
| `8-23` | 16 | 103.9 / 112.2 | **108.05** | 现行 |
| `8-21` | 14 | 97.5 / 98.5 | 98.0 | −9.3% |
| `8-19` | 12 | 95.0 / 104.1 | 99.55 | −7.9% |

池已经整体在 16 个 E 核上、一对一铺满，缩核只是少人手，每 worker 的专家份额反而变大。
**16 就是这条线的上限，不要再缩。**（同理，`--host-core last` 在 WSL2 里也是空转：引擎看不见 P/E 核，
中断在 Windows 侧，见 4.7。）

### 5.6 `--adapt-every 0`（32K）：采纳过，已回退

单一 prompt 反复测 +5.2~6.6%；换成 5 个不同主题的 8K prompt 后，decode 命中率卡在 25% 不升
（adapt 12 是 39.9 → 76.0），decode 中位 82.0 对 85.6。**凡是"让缓存不更新"的优化，都必须用
多主题混合负载验一遍**，单 prompt 电池会系统性高估它。完整数据见 4.9。

### 5.7 sm_120 的 11 个默认开关：别整体关，也别单独关 ADAPT_FETCH（2026-12-10）

引擎启动时会打印它给 sm_120（Blackwell）默认打开的 11 个加速开关：

```
HC_UPMIX Q80_ROWS1 EXP_MODE SIDE_MIXER DEQUANT_SIDE QFUSE LFUSE
PLE_COMPACT PLE_COPY_STREAM PREFILL_NVFP4 ADAPT_FETCH
```

`STRATA_SM120_PERF=0`（或 `STRATA_DEFAULTS=026`）一次关掉全部；单独设某个变量时以你的值为准。
32K 档三轮交替实测（26K prompt，三臂回答指纹全为 `acc64746dfad`/131 字）：

| 臂 | decode 三轮 | 中位 | prefill 中位 |
| --- | --- | ---: | ---: |
| 默认（11 个全开） | 104.9 / 101.6 / 109.2 | **104.9** | 1440 |
| `STRATA_SM120_PERF=0` | 103.9 / 103.4 / 101.0 | 103.4（−1.4%） | 1616 |
| `STRATA_ADAPT_FETCH=0` | 87.1 / 108.8 / 95.4 | 95.4（**−9.1%**） | 1492 |

- 整体关掉只掉 1.4%，但**方差明显收窄**（101.0–103.9 对 101.6–109.2）。想要确定性可以考虑，
  代价是放弃 PREFILL_NVFP4 等预填充优化（prefill 中位反而高 12%，但 prefill 波动太大，不作判据）。
- **`ADAPT_FETCH=0` 不要设**：它是卡 ≤16 GiB 时的专家预取，关掉 −9.1%。官方注明它"不保证逐字相同"，
  但同配置下的复现性是好的（我们所有指纹测试都稳定），所以这个理由不足以换 9 个百分点。
- `STRATA_LFUSE=0` 单独关的代价在噪声内（101.95 → 99.6，两轮；prefill 反而 +7%）。
  **它对应 issue #9126**：sm_120 + 0.1.77 下，会话空闲 10–30 分钟后再续，re-read 尾部会出现
  `non-finite logits (#879)`、HTTP 503、0 token；设 `STRATA_LFUSE=0` 可解。我们 32K 档的 re-read
  只有几万 token（该报告是 70 万），未复现。**遇到"闲置后第一句收到 503/空回复"再设，不必预防性关。**

### 5.8 显存是零和的：加专家槽 = 拿走预填充缓冲（2026-12-10）

社区复盘（B 站《8GB 显卡榨出 103.3 tok/s》，BV1HBCez4EDd）给的原则是"显存预留调到 192 MB、
专家槽 1600+ 是甜点，保留越大专家缓存越小"。在本机实测**不成立**，因为那条经验来自 8 GB 卡上
把专家权重整体搬进 RAM 的引擎；本机当时（22 GB 的框、部分常驻池）只能装 13 GiB 专家，
剩下 3.2 GiB 走页缓存，8 GB 显存被专家槽 + KV + 预填充借出缓冲三方分，任何一项多拿都直接压另一项。
**全池热晋（§4.12）之后机制不变**：32K 加载后 free 781 MiB，加 200 槽同样会把预填充借出缓冲挤掉。

先澄清一个参数语义：**`--vram-reserve-mib` 不占显存**，它是加载后的"最低 free"检查阈值。
同一 ec 下 reserve 320 与 512 的 free 完全相同；它只决定引擎是否打印
`LOW: requests may stall`。真正限制槽数的是 `--expert-cache` 这个显式上限（每 100 槽 = 162 MiB）。

32K，5 个不同主题的 7.5K prompt，两轮交替：

| 臂 | `--expert-cache` | free | prefill tok/s | 第 5 个 TTFT | decode 中位 | 命中率末轮 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线（当时手调 1600） | 1600 | 709 MiB | 1398–1580 | 4.92 s | 90.6 | 68.1% |
| +200 槽 | 1800 | 383 MiB | **755–1138** | **8.53 s** | 92.4 | **76.9%** |
| 仅 KV 常驻 | 1600 | 803 MiB | 1330–1521 | 4.97 s | 93.2 | 71.2% |
| KV 常驻 +1650 槽 | 1650 | 721 MiB | 1511–1614 | 4.87 s | 88.0 | 71.2% |

- **+200 槽确实抬高命中率 8.8 个点、decode 约 +5%，但预填充掉 30–45%、TTFT 翻倍**。原因是
  预填充要借 407 个专家槽当临时缓冲（0.65 GiB），free 只剩 383 MiB 时借不满，退化成走盘。
  长 prompt 场景（agent、RAG）净负。
- `--kv-resident 20480` 把 32K 的 KV 从 0.49 GiB 压到 0.30 GiB，**白腾 94 MiB**（free 709 → 803），
  prefill 与被测前持平。但 94 MiB 只值 58 槽，配 `--expert-cache 1650` 后 free 回到 721、
  prefill 保持 1511–1614，**+50 槽在 7.5K prompt 下只换来 2 个点命中率，decode 在噪声内**。
- 想按那条经验"牺牲草稿头换槽"也走不通：`--draft` 只有 `mtp|dflash2` 两个值，去掉 dflash2 会
  **回落到 MTP，反而多占 0.9 GiB**（dflash2 只占 232 MiB）。

**结论：不要为了加槽去手调 `--expert-cache`**（降 `--vram-reserve-mib` 是空转，加槽会挤掉预填充
借出的缓冲）。现行做法是交给 `--expert-cache auto`（§4.12），加载后 free 781 MiB 是预填充的护栏。
真要并发的路径是"32K 也切 KV 常驻 + `--batch 2`"（报告那条），单路不需要，等真有并发需求再测。

---

### 5.9 `--host-core sibling`：本机等价于 `first`（2026-12-10）

上游第三方项目（`913688905/Qwen4-8G-32G-Six-Modes`）的 6 号档用了 `--host-core sibling`，
目标是"把 host 线程钉到池核的 SMT 兄弟核，别抢 P 核"。本机**这台 CPU 没有 SMT**
（24 逻辑核 = 24 物理核），所以 sibling 解析回它自己：

```
--host-core first   -> strata serve: host thread on 0 (draining too) (--host-core first)
--host-core sibling -> strata serve: host thread on 0 (draining too) (--host-core sibling)
```

两行**落在同一个核**，因此 A/B/B/A 测不出差别（中位 130.8 / 116.8 对 126.4 / 125.9，
差 1.9%，远小于 ±15% 噪声）。早期两轮看到的"131.2 vs 122.5"是顺序漂移。

---

## 6. 引擎迁移记录

| 版本 | 结果 |
| --- | --- |
| 自编 0.1.73 + 4 补丁 | 官方 0.1.75.1 拒绝 Qwen4 的 DFlash2 包（`the pack's shape is not the Flash-Next drafter`），只能自编 |
| 官方 **0.1.76** | `--draft dflash2` 进主干，但需 `--mtp-draft-vocab`。同长度 prompt：32K +89%、64K +177%、128K +73%、262K +74%、512K +176% |
| 官方 **0.1.77**（App 0.2.29） | 32K +8%、64K +15%、128K +8%、512K +12%、262K 打平；**方差异显著收窄**（32K 82–92→90–92，512K 33–73→56–62）。另修了「思考结束后接代码块，答案被吞进 reasoning」的 bug |
| 官方 **0.1.79**（App 0.2.30） | 默认配置下 32K/512K 无差；新增收益来自 `STRATA_QSA_K8V4_TC=1`（预填充 +6~8%，见 4.14） |
| 官方 **0.1.81**（App 0.2.32） | 必须用 `strata-q4-lite` 包（主包报 geometry not whole blocks）；262K decode +2.5~4%（噪声内）、预填充持平；采纳 `STRATA_PF_MXFP8=1`+`STRATA_PF_OWN_CHUNK=1`（预填充 +8~9%）和 `STRATA_PREFILL_WARM=0`（启动 −16~30 s），见 4.16 |
| 官方 **0.1.83**（App 0.2.33） | 实测与 0.1.81 持平（无收益无回退；新开关全在 RTX 30/AMD/macOS）；按 2026-12-17 更新准则默认升级，见 4.17 |
| 官方 **0.1.84**（App 0.2.34；0.2.35/0.2.36 无 NVIDIA Qwen4 新包） | 必须用 `strata-q4-lite` 包（562.5 MB）；官方 RTX 5070 上 logits 与 0.2.33 逐位相同；本机 262K 对照持平（r1 decode 108.5 vs 121.6、预填充 ~2499 vs ~2204；后续轮次宿主换页两版同降）；新增 28 个 KQP_*/REPEATABLE；按更新准则升默认，见 4.18 |
| 官方 **0.1.89**（App 0.2.37；0.2.38–0.2.40 无新 q4_lite 包；Control 0.1.92 随 0.2.40） | 必须用 `strata-q4-lite-0.1.89-linux-x86_64-cuda-cuda13.tar.gz`（585.7 MB，sha256 `f047c852…8c0e`）；**WSL 必须 `STRATA_KV_AUTO_RESIDENT=0`**（auto KV-spill 的 cudaHostRegister 失败，上游 #10942），且 `--vram-reserve-mib` 512→544 保住 6144 预填充块；262K 对照 decode 120–129 vs 120–125、预填充 2290–2430 vs 2475–2550（−3~7%，噪声内）→ 持平，升默认，见 4.20 |
| 官方 **0.1.94**（App 0.2.42；0.2.41 先到 0.1.93、0.2.42 到 0.1.94；Control 0.1.94 随 0.2.42） | 必须用 `strata-q4-lite-0.1.94-linux-x86_64-cuda-cuda13.tar.gz`（638.1 MB，sha256 `80857f30…a12c324`）；配置不变（WSL 仍 `STRATA_KV_AUTO_RESIDENT=0`，`--vram-reserve-mib 544`）；262K 冷启 ABBA decode **116–121 vs 84–85（+36~44%）**，预填充健康态持平 ~2340–2370；槽 1510 / free 613（0.1.89 1502 / 605），升默认，见 4.21 |
| 官方 **0.1.97**（App 0.2.45；0.2.43/0.44 的 0.1.95/0.1.96 是 Hy4.1/NemoChonk；0.2.46 沿用 0.1.97，Control 0.1.98 随 0.2.46） | 必须用 `strata-q4-lite-0.1.97-linux-x86_64-cuda-cuda13.tar.gz`（v0.2.45，839.8 MB，sha256 `b05784a8…f57fce`）；配置不变；262K 冷启 ABBA decode **128.6 vs 78.7（+63%）**、预填充持平（2280 vs 2305），槽 1747 / free 521（0.1.94 1510 / 613），仍 2×6144；512K 流式档可启动（1560 槽）；同日晚复测：`--spec`/`--kv` 保持 Control 默认 6/0.35 + k8v4、六档全起、512K 长 prompt 473,721 token 通过、0.1.97 vs 0.1.94 的 512K decode −7%/预填充持平，升默认，见 4.23 |

回滚：0.1.94（及 0.1.89/0.1.84 等旧目录）原样保留，`STRATA_ENGINE=$HOME/qwen4-engine/0.1.94/strata`（并把 profile 的
`exe`/`vision.exe` 指回 0.1.94）即可。

**serve 层（Control）**：0.1.73 时代源码 checkout（`~/qwen4-strata`，带本地补丁）→ 官方 `strata-control-0.1.87`
（v0.2.36 预打包，解压到 `~/qwen4-control/0.1.87`，见 4.19）→ 官方 **`strata-control-0.1.92`**（v0.2.40，
解压到 `~/qwen4-control/0.1.92`，见 4.20）→ 官方 **`strata-control-0.1.94`**（v0.2.42，解压到
`~/qwen4-control/0.1.94`，见 4.21）→ 官方 **`strata-control-0.1.98`**（v0.2.46，解压到
`~/qwen4-control/0.1.98`，见 4.23）。回滚 `STRATA_CONTROL_ROOT=$HOME/qwen4-control/0.1.94`（或 0.1.92 / 0.1.87 / `$HOME/qwen4-strata`）。

**每次换引擎必重测 `--spec` 与 `--kv`**，两者都会反转。注意自 Control 0.1.98 起 `--spec`/`--draft-conf`
由服务端 `drafting.apply` 注入，profile `args` 里写的不生效，要改用 profile 顶层 `"user_args"`（4.23）；`--kv` 仍走 args。

---

## 7. 踩坑全表

| # | 现象 | 原因 | 解决 |
| --- | --- | --- | --- |
| 1 | `unknown argument: serve` | `serve` 不是子命令 | 写成 `strata --serve ...` |
| 2 | `the pack's shape is not the Flash-Next drafter` | 0.1.75.1 硬编码 Flash-Next 形状 | 自编 0.1.73 + 4 补丁（0.1.76 起不需要） |
| 3 | 草稿层被静默丢弃，解码腰斩 | 8 GB 卡放不下 MTP Q8（1.87 GiB） | 换 DFlash2（232 MiB） |
| 4 | exit 2，日志 `needs --native SHARD1, --spec T (T>=2) and --prefill CHUNK` | native(IQ) pack 必须同时给 `--spec` 与 `--prefill` | profile 里显式写 `--spec 6` |
| 5 | `--resident-cpu-experts requires --mmap-experts and a static --expert-profile` | 给了常驻预算却没给热度表 | 补 `--expert-profile` |
| 6 | `FileNotFoundError: .../runtime/xxx.log` | server.py 不创建日志目录 | 启动前 `mkdir -p $MODEL_ROOT/runtime` |
| 7 | 512K 档短对话也照占整档 KV | 档位 KV 总量按最大上下文预留，锁页内存白扣 | KV 走弹性（`--kv-grow`），短对话只占 0.16 GiB（4.1） |
| 8 | `--kv-grow` 看着加了但没生效，日志 `--kv-grow is off` | 同时给了 `--kv-resident` 或正数 `--resident-budget-gib` | **两个都删掉**（4.12），别再用 `--kv-resident` 手动分流 |
| 9 | Windows 上 `ln -sfn` 建软链不可靠 | 需管理员或退化为复制 10 GB | profile 的 `--ple-gguf` 直指 shard2 原件 |
| 10 | `objdump` 见 166 个函数含 zmm | AVX-512 内核由 CPUID 派发 | 实跑验证不崩即可 |
| 11 | `.wslconfig` 报"未知的键" | WSL 3.x 改了键位置 | `autoMemoryReclaim`/`sparseVhd` 移到 `[experimental]` |
| 12 | mmproj 有、模型却不认图 | 缺读图器 + 引擎参数缺 `--vision` | 编 `terminal/tools/vision/own`，profile 加 `vision` 段 |
| 13 | 图片请求变慢 | 图片走非 layer-major 预填充 | 设计如此，接受 |
| 14 | `content` 为空字符串 | 短 `max_tokens` 被 `reasoning_content` 吃光 | `max_tokens ≥ 200`，或渲染 reasoning 字段 |
| 15 | 删了 30 GB，磁盘可用没变 | 安全删除钩子把文件送进回收站 | 清 `$RECYCLE.BIN` 里本项目的条目，勿整体清空 |
| 16 | 预热阶段速度忽高忽低 | 页缓存 + 自适应层级初始状态 | 每个变体跑两轮，只取第二轮 |
| 17 | 任务管理器 GPU 占用一直 0% | CUDA 计算不计入"3D"统计，且 WSL 里的进程看不到 | 用 `nvidia-smi`；32K 600 token 采样 GPU 峰值 99% / 均值 82%，CPU 27–71% / 均值 64% |
| 18 | 64K 档沿用 32K 参数会 OOM | 64K 的 KV 总量是 0.51 GiB，32K 只有 0.27 GiB | 现在五档统一弹性 KV + k8v4（4.1），不再需要 `--kv-resident` |
| 19 | 0.1.76 起 `--draft dflash2` 启动即退出 | 新引擎要求草稿词表 | 加 `--mtp-draft-vocab .../draft_vocab.bin` |
| 20 | 同一套参数换引擎后变慢 | `--spec` 与 `--kv` 都随引擎反转 | 0.1.73→2、0.1.76→4、0.1.77→6 |
| 21 | 同一配置两次测出 52 和 80 | 波动 ±25%，单次 A/B 把噪声当优化 | 交替各 4 次比中位；差异 <20% 不认 |
| 22 | 长 prompt 预填充只有 1500 tok/s，调 CPU 份额没用 | 瓶颈是专家被重复搬运，不是并行度 | 分层块要与 `--prefill` 成整数倍：全池下 6144（=2048×3），旧池下 16384（4.6） |
| 23 | 同一档测出两个 prompt 长度（188K / 226K） | 两份脚本共用 `2.05` 系数但除数不同（一个写死 6、一个 10） | 系数改实测 1.71，除数一律 `len(NEEDLES)` |
| 24 | 加 `--prefill-head-alias` 后引擎静默退出 | 它要 `--short-read 0` 且 `--expert-cache 1/auto`（拿输出头借缓存地盘） | 需要专家缓存的机器用不了 |
| 25 | 环境变量写进脚本了，profile 里却没有 | `TIER_ENV` 定义了却从没参与 `cfg["env"]` 组装 | 按档合并 `{**COMMON_ENV, **TIER_ENV.get(tier, {})}` |
| 26 | 日志说 worker 在 1–22，改了 `POOL_CORES` 也没变 | 日志是追加写的，`grep -m4` 读到上一次启动的行 | 看 `tail`；实际落点会打印 `your --pool-cores list` |
| 27 | 对照组和实验组只差噪声 | profile 里已有 `STRATA_POOL_CORES`，`env=""` 只是"不覆盖"不是"清空" | 用 `MIG_UNSET=<VAR>` 显式摘除 |
| 28 | 抬高 `--resident-budget-gib` 反而更慢 | 引擎判断页缓存留不住回来的专家，主动切成 `unbuffered` | 13 是共存点，别抬（见 4.4） |
| 29 | 启动到 `almost ready` 后 `Server exited`：`pinned-memory-exhausted` / `free graphics memory could not be read` / 建不出 stream 或预填充缓冲（三种签名同一机制） | 16.25 GiB arena 全量 `cudaHostRegister` 后 Windows 只剩 ~1 GB 空闲，WDDM/锁页预算塌掉，小块 CUDA 分配随机失败 | 已改为 `STRATA_ARENA_PIN_GIB=14` + `STRATA_PIN_BY_NEED=1`（按路由热度锁最热的 13.6 GiB，decode 无损）；应急顺序仍是重试 → `drop_caches` → `wsl --shutdown`（见 7.1） |
| 30 | 0.1.81 启动即 `native experts: expert geometry is not whole blocks` | 下成了 `strata-engine-0.1.81` 主包，编译期几何不是 q4_lite（H/FF ≠ 2048/512） | 换 `strata-q4-lite-0.1.81-linux-x86_64-cuda-cuda13.tar.gz` 解压到 `/root/qwen4-engine/0.1.81/`（4.16） |
| 31 | `STRATA_PCIE_FAST_LINK=1` 后 decode 从 112 掉到 78 | 该开关把 `pcie_frac` 从默认 0.55 直接拉到 1.00（无 `--pcie-frac` 覆盖） | 不要开；保持引擎默认 `pcie_frac 0.55`（4.16） |
| 32 | 0.1.89 启动即 `session_init failed`：`KV streaming: the lazy host copy cannot pin 12.8 MiB more (to 16384 cells)` | 0.1.89 默认 auto KV-spill 要用 `cudaHostRegister(mapped)` 锁页 host KV，WSL2 下 `cudaHostGetDevicePointer != p` 失败（上游 #10942；与 `STRATA_ARENA_PIN_GIB` / 旧 env 无关） | 六档 `STRATA_KV_AUTO_RESIDENT=0`（回落 `--kv-grow`）；`STRATA_PF_FUSED=0` 保持关（8 GB 上 fused 预填充 #9949） |
| 33 | 0.1.89 加完 #32 能起，但长 prompt 预填充 ~2000（0.1.84 是 ~2500），日志 `3 super-chunk(s) of up to 4096 ... 19902 blobs (33.9 GB)` | auto 槽 1522 只剩 423 MiB free，引擎把 6144 超级块降到 4096，流式专家 23.6→33.9 GB | `--vram-reserve-mib` 512→544（auto 给 1502 槽、free 455 MiB → 恢复 2×6144/23.5 GB）或显式 `--expert-cache 1500`（4.20） |
| 34 | 0.1.89 在环境多占 ~74 MiB 显存时（启动 1483 槽、idle free 531 MiB）预填充掉到 3×4096 / ~1957，decode 跌到 ~84 | 0.1.89 自身显存开销比 0.1.94 大 ~82 MiB，free 低于 455 阈值就退超级块、并进入约束路径 | 升 0.1.94：1510 槽 / idle free 613 / 预填充 457–581，两轮都保持 2×6144、decode 116–121（4.21） |
| 35 | 512K 档用 `--kv-resident 20480` 后，沿用公共 `STRATA_ARENA_PIN_GIB=14` 启动失败：`pin by need ... the driver refused the next one` → `expert cache auto: 0.00 GiB free -> 0 slots` → `the embedding buffer failed` | 流式 KV 启动就 `cudaHostRegister` 锁 3.98 GiB host KV，与 arena 共享锁页额度；14 + 3.98 超出本机可行锁页量（2026-12-25 实测） | 512K 档 `STRATA_ARENA_PIN_GIB=10`（总锁页 13.98 GiB），1269 槽 / free 609 MiB，48.3 万 token 通过（4.22） |
| 36 | profile 里写 `--spec 4 --draft-conf 0.55`，引擎实际命令行仍是 `--spec 6 --draft-conf 0.35` | Control 0.1.98 的 `strata_control/drafting.py::apply` 按草稿器重写这两个参数，args 里的值被覆盖；只有 profile 顶层 `"user_args"` 里的才保留（`user_args.capture/merge`） | `--spec`/`--draft-conf` 不写进 profile args，由 Control 注入（本卡 6 / 0.35）；核对最终参数看 `pgrep -af "strata --serve"` 或日志 `engine started` 行；要改用 `user_args`（4.23） |
| 37 | `wsl --shutdown` / `--terminate` / `-l` 全部挂住（超时 rc 124），`vmmemWSL` 停在 ~0.9 GB 结束不了（拒绝访问） | 测试脚本在引擎加载期被中断，Linux 侧进程卡在驱动里，VM 关不掉 | 管理员 PowerShell `Stop-Process -Name vmmemWSL -Force`（或 `taskkill /F /PID <pid>`）即可恢复；后台测试不要在其加载窗口里中断（4.23） |

### 7.1 启动期 CUDA 分配失败（同一机制三种签名）：已用 14 GiB 按需锁页处理（2026-12-13 起，12-15 定论）

**现象**：窗口打到 `almost ready ...` 之后 `Server exited`，`serve` 抛 `EngineDied`。引擎日志末尾有三种签名，全都在 `loaded 16.25 GiB` + `expert arena: cudaHostRegister PORTABLE ok` 之后：

```
①  strata generate: could not warm up the GPU host-callback thread (continuing)
   strata: the free graphics memory could not be read (out of memory, error 2)
   → expert cache auto: 0.00 GiB free -> 0 slots → the embedding buffer failed
②  strata hc: CUDA0: the check of split/staged could not run (no room for the check (10 MiB))
   strata serve: verify: mapped staging allocation failed [pinned-memory-exhausted]
③  prefill: STRATA_PLE_COPY_STREAM=1: the upload stream could not be created
   strata serve: prefill: host buffers or events for a chunk of 2048 tokens  (静默 exit 1)
```

注意②的前一行："10 MiB 的检查都没地方放"；③连一个 CUDA stream 都建不出来。

**机制（12-15 实测）**：这台 31.4 GB 机器上，`memory=26GB` 的 WSL 加载完引擎后 guest 已用 20–22 GB；
同一时刻 **Windows 空闲内存只剩 1.0–1.1 GB**（`vmmemWSL` WS 22 GB / Private 32.3 GB——超 26 GB 的部分
就是 GPU/锁页的双记账）。16.25 GiB 的 `cudaHostRegister` 把 WDDM 共享预算压到底，之后任何小块
CUDA 资源（显存查询、10 MiB 检查块、stream、2048-token 缓冲）都可能被拒——**成败取决于那一瞬
Windows 侧还剩多少内存，所以签名每次不一样**。当天 8 次启动只成 3 次（16:51 / 16:57 / 16:59 败，
17:01 成，17:04 败，17:08 成，17:11 败，17:14 成）。这也和 12-14 20:29 的 "GPU 0%、160 MB/s 冷读"
是同一水位（那次 Windows free 0.8 GB、vmmem WS 被 trim 到 2.8 GB）。

**处置（12-15 已采纳进 `COMMON_ENV`，六档统一）**：`STRATA_ARENA_PIN_GIB=14` + `STRATA_PIN_BY_NEED=1`。
不是随便少锁 2.25 GiB，而是**按路由热度锁最热的 13.6 GiB**，剩下最冷的 2.65 GiB 留成可换页：

```
strata generate: pin by need: 1581 ranges, 13.60 GiB pinned, 100.0 % of the non-resident experts (40 of 40 layers have a PCIe share)
strata generate: pin by need: 1581 ranges registered (14335 MiB), the cap was reached
```

- **启动**：改后 6/6 成功（含 `wsl --shutdown` 冷启、杀进程 2 s 后重起、以及间隔 7 s 的连续重起）。
- **性能**：`reasoning_effort=off`、256-token 回答，同机交替：原 86.5 tok/s（中位，4 次预热后）
  vs 改后 87.7（中位，4 次预热后）——在 ±15% 噪声内，**未见损失**（最冷的专家本来就很少被路由）。
  采样时原配置另有一轮 79.4（3 次均值）；改后有两轮 86.8 / 89.0（均值）。**长 prompt 预填充未单独 A/B**。
- **残留**：改后加载期 Windows 空闲只从 1.0 提到约 1.5 GB（因为未锁的 arena 仍占 guest RAM），
  不是"内存宽裕了"，而是 WDDM 记账少了 2.65 GiB 锁页。样本 6 次，若再反复降到 `12`。
- **历史**：12-14 那版写的是"不要照日志建议设 `STRATA_ARENA_PIN_GIB=14`：专家 DMA 要走非锁页内存"。
  当时只在"全锁页、靠重试过"的语境下推测，**没有测过性能**；12-15 的 A/B 结果推翻了它，改按上面执行。

**应急顺序**（若哪天仍撞上）：
1. 原样重试一次（几十秒）；
2. 还失败：`echo 3 | sudo tee /proc/sys/vm/drop_caches`（只丢页缓存，不动进程）；
3. 同一会话里反复出现：`wsl --shutdown`，等 10 秒再进；
4. 仍不行才重启电脑（引擎日志的原话）。
`serve-tier.sh` 起服务前会等旧引擎进程退出（最多 20 s），避免 pkill 后 2 s 就重新锁同一个 arena。


---

## 8. 验证流程

改完配置必须走这几步，缺一步都可能把噪声当成果：

1. **重新生成 profile**：`python3 profiles/gen-profiles.py`，然后 `python3 -c` 打一遍五档的
   `kv / spec / pool`，确认值写进去了（踩坑 25 的教训：改了字典不等于改了 profile）。
2. **真实路径冒烟**：`bash scripts/serve-tier.sh 32k`，确认日志有
   `session is up (engine 0.1.77)` 和 `your --pool-cores list`，`/proc/<pid>/exe` 指向 0.1.77。
3. **交替 A/B 多轮**：`screen.py --tier 262k --rounds 4 --configs ...`，或手写 `battery-*.sh`。
4. **精度**：`bench-prec.py <tier>:<kv>` 应 10/10；5 针检索应 5/5；`ans_md5` 对比是否逐字相同。
5. **动缓存/多轮相关的项，要另测 TTFT**：`bench-turn.py` 跑 `mode=switch`，看切回时的 `reused`
   和 TTFT。单请求 bench 的 tok/s 对这类改动完全不敏感（会话缓存开着时稳态数字一字不变）。
   判定 restore 是否无损要用 `t-verify.py` 比**全文 md5**，不是看速度快慢。
6. **判断**：中位差异 ≥20% 且交替不交叉，才算真结果。

---

## 9. 禁止事项

- **不要**把 `.wslconfig` 的 `memory` 抬到 **26 GB 以上**。全池（20.2 GiB）+ 会话缓存的门槛正好是
  26 GB（4.12）；27 GB 那次直接 OOM 强制退出 + WSL 句柄损坏，重启才恢复。26 GB 是实测上限。
- **不要**给 `--resident-budget-gib` 或 `--kv-resident`（4.12），也不要手调 `--expert-cache`、
  别为了加槽去压 `--vram-reserve-mib`（5.8 显存零和）。
- **不要**照抄别的引擎版本的 `--spec` / `--kv`，必须重测。
- **不要**只测一轮就下结论，尤其是 262K 和 512K 两档。
- **不要**设 `STRATA_NO_ARENA_THP=1`（会让 16.25 GiB 专家 arena 退回 4 KB 页，4.13）。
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
`bench-long.py` / `bench-steady.py`（口径对照）、`screen.py`（多配置交替）、`battery-*.sh`（可复现的测试矩阵）、
`bench-turn.py`（多轮 / 会话切换的 TTFT）、`t-verify.py`（restore 逐字比对）。
这三个（`screen.py` / `bench-turn.py` / `t-verify.py`）都依赖 `bench-migrate.py` 的 `MIG_*` 约定，改一处要三处一起看。
