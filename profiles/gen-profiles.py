#!/usr/bin/env python3
"""生成三档运行 profile（32K / 128K / 512K）。

用法：
    export STRATA_ROOT=$HOME/qwen4-strata
    export MODEL_ROOT=$HOME/qwen4-models
    python3 gen-profiles.py

输出：与本脚本同目录的 run-32k.json / run-128k.json / run-512k.json

三个档位只差三个参数（上下文长度、KV 驻留策略、专家常驻预算），其余完全一致。
expert-cache 的取值是实测结果，见 README 的"实测数据"一节。
"""
import json
import os
import pathlib
import sys

STRATA = os.environ.get("STRATA_ROOT", "").rstrip("/")
MODELS = os.environ.get("MODEL_ROOT", "").rstrip("/")
if not STRATA or not MODELS:
    sys.exit("请先导出 STRATA_ROOT 与 MODEL_ROOT")

OUT = pathlib.Path(__file__).resolve().parent

# 2026-12-25 0.1.89 -> 0.1.94（App 0.2.42；0.2.41 先升 Qwen4 引擎到 0.1.93，0.2.42 到 0.1.94；
# 资产 strata-q4-lite-0.1.94-linux-x86_64-cuda-cuda13.tar.gz 638.1 MB，sha256 80857f30...a12c324；
# Control 0.1.94 COMMIT 64056e7d）。本机 262K 冷启 ABBA：decode 115-121 对 0.1.89 的 84-85
# （+35~42%），预填充持平（~2370）；加载后 free 613 MiB 对 605、槽 1510 对 1502，持续保持
# 2x6144 超级块。WSL 仍必须 STRATA_KV_AUTO_RESIDENT=0（#10942 仍 open），--vram-reserve-mib 544
# 保留（0.1.94 下给 1510 槽 / free 613），按更新准则升默认。
# 2026-12-30：0.1.94 -> 0.1.97（App 0.2.45；0.1.95/0.1.96 是 Hy4.1/NemoChonk，q4_lite CUDA13 在 0.2.45 到 0.1.97；
# 0.2.46 沿用 0.1.97 并升 Control 0.1.98）。资产 strata-q4-lite-0.1.97-...tar.gz 839.8 MB，sha256
# b05784a8...f57fce；Control 0.1.98 COMMIT d339af10。本机 262K 冷启 ABBA（Control 固定 0.1.98）：
# decode 128.6 对 0.1.94 的 78.7（+63%），9.9K 预填充持平（2280 对 2305），槽 1747 / free 521（2x6144）。
# 512K 档流式 KV 仍正常（1560 槽）。按更新准则升 0.1.97。
# 2026-12-31：0.1.97 -> 官方 0.1.99（App v0.2.47，引擎与 Control 同版 0.1.99）。资产
# strata-q4-lite-0.1.99-...cuda13.tar.gz 844,527,965 B，sha256 b7141c84...16f656；Control 0.1.99 COMMIT 03bfd7fa。
# 本机 262K 冷启 ABBA（0.1.97+Ctrl0.1.98 对 0.1.99+Ctrl0.1.99）：decode 112.0 对 113.4（−1%，噪声内）、
# 9.9K 预填充 ~2290 对 ~2340（−2%，噪声内）、槽 1800 对 1802 / free 609–611、仍 2x6144；六档全起
# （512K 1559 槽、1M 1107 槽）。STRATA_KV_AUTO_RESIDENT=0 仍需保留（去掉后同样走 eager pin 回退）。
# 新 elastic GPU vision（vision.gpu=true，8 GB 可用）：首图 19.4 s、之后 ~1 s（CPU 4.66 s），默认仍 CPU。
# 按更新准则升 0.1.99。
# 2027-01-01：0.1.99 -> 0.1.100（App v0.2.48，引擎与 Control 同版 0.1.100）。资产
# strata-q4-lite-0.1.100-...cuda13.tar.gz 734,287,111 B，sha256 ae802437...a2dcea；Control 0.1.100 COMMIT 0ad1f3d2。
# 262K 短对话 ABBA（0.1.99+Ctrl0.1.99 对 0.1.100+Ctrl0.1.100）：decode 125.0 对 120.1（+4%）、9.9K 预填充持平。
# **Control 0.1.100 的 vram_fit 会在 8 GB 卡、ctx>=128K 时自动加 --kv-resident 20480 并关掉 --kv-grow**：
# 262K 实测 host 多 1.99 GiB 锁页 KV、长请求后 MemAvailable 只剩 1.4-2.0 GB、97K 长 prompt decode −20%。
# 用 profile 顶层 user_args 钉 `--kv-resident 0`（128K/262K）回到 --kv-grow，长上下文 ABBA 与 0.1.99 持平
# （97K decode 65.5 对 70.7、预填充 2257 对 2222、内存同）；1M 用 user_args 钉回原有 20480（否则被 fit 降到 4096）。
# 按更新准则升 0.1.100。
ENGINE = os.environ.get("STRATA_ENGINE_DIR") or os.path.expanduser("~/qwen4-engine/0.1.100")
# 0.1.81-0.1.84 必须用 strata-q4-lite 包（shape=q4_lite）；strata-engine 主包报
# "expert geometry is not whole blocks"（几何不是 2048/512）。
# 2026-12-17 0.1.81 -> 0.1.83（App 0.2.33）：实测与 0.1.81 持平，按"持平或有提升默认可更新"升级。
# 2026-12-21 0.1.83 -> 0.1.84（App 0.2.34；0.2.35/0.2.36 的 NVIDIA Qwen4 无新包）：实测持平，同样升级。

# 与引擎内置数值相关的常量，其余留空走引擎默认
COMMON_ENV = {
    # 不要加 STRATA_NO_ARENA_THP=1。它会让专家 arena 退回 4 KB 页
    # （16.25 GiB ≈ 420 万页），TLB 压力大。去掉后 AnonHugePages 16.4 GB / 20.2 GB RSS
    # （2 MiB 页 ≈ 8 千个）。两轮测量都为正：A/B/B/A 四块 89.0 -> 97.6（+9%，
    # 机器当时处于低态）；A/B/A/B/A/B 六轮逐对 +2.9/+4.5/+6.2%（中位 +4.5%，
    # 机器已恢复）。单轮幅度小于 ±15% 噪声，采纳理由是机制清楚 + 零成本，
    # 引用时说"+2~9%，小于本机噪声"。输出 md5 逐字不变。
    "STRATA_DF2_HEAD": "native",
    "STRATA_PREFILL_LAYER_MAJOR": "1",
    "STRATA_PREFILL_LM_R": "vram",
    # 分层预填充的超级块：一次过层的 token 数。块越大，同一批专家只需流一次，减少重复搬运。
    # 旧值 16384 是在"部分常驻池"（仍有 3.2 GiB 专家走盘）下测的：6144 -> 16384 使 23 万 token
    # 预填充 1518 -> 2028 tok/s（+34%）。换成全池热晋后显存余量收窄到 650 MiB 左右，
    # 2048 x 3 = 6144 与 --prefill 2048 整数倍咬合，实测四档预填充反而更高，改回 6144。
    "STRATA_PREFILL_LM_TOKENS": "6144",
    "STRATA_PREFILL_LM_MARGIN_MIB": "112",
    "STRATA_PF_FUSED": "0",
    "STRATA_RESIDENT_PIN": "0",
    "STRATA_PF_HC_REGION": "1",
    "STRATA_EMB_REUSE_ACCOUNT": "1",
    # 0.1.79 新增：k8v4 的 prompt attention 走 INT8 tensor core（m16n8k32 IMMA），默认关。
    # 2026-12-13 实测（近满 prompt，每次独立启动，多轮交替）：
    #   32K 预填充 2055–2132 -> 2210–2302（+6.4~8%），TTFT 12.4 -> 11.5 s
    #   128K 预填充 2178/2214 -> 2309/2379（+6.6%），TTFT 47.2 -> 43.2 s
    # 8 个默认样本与 8 个 TC 样本区间不重叠；只换 prompt 侧内核，decode 不变。
    # 精度：10 针 × 4 臂 content md5 全同（ddfddfb3db07，292 字，10/10）。
    # 它有逃生口 STRATA_QSA_K8V4_TC_EXACT=1（强制回精确路径），说明 TC 不是 bit-exact，
    # 换材料/换任务后要重验。0.1.77 的二进制里没有这个名字，设了也是空转。
    "STRATA_QSA_K8V4_TC": "1",
    # 0.1.73 上这个参数能 +20%（1536 -> 1823）；0.1.76 分层预填充路径下实测无效
    # （NT=8 与 NT=32 在 32K/512K 两档都是 1327-1536 无规律），保留只为回滚兼容。
    "STRATA_PREFILL_CPU_SHARE_NT": "32",
    # 混合 P/E 核（8P+16E）上，"静态行切片 + L3 预取"同时开会互相拖累：
    # 快核等慢核，实测解码 66-80 -> 86-102 tok/s（+31%），检索仍 5/5。
    # 上游 PR #8693 让 STATIC=0 与 L3_PF=1 可以共存；官方 0.1.76 尚未合并，这里两个都关。
    "STRATA_POOL_STATIC": "0",
    "STRATA_L3_PF": "0",
    # 2026-12-15：专家 arena 只锁 14 GiB，并按路由热度挑着锁（PIN_BY_NEED）。
    # 31.4 GB 机器上 26 GB WSL + 16.25 GiB 全量锁页会把 Windows 压到 ~1 GB 空闲，
    # 加载期的小块 CUDA 分配随机失败（pinned-memory-exhausted / 读不到显存 / 缓冲建不出）。
    # 改后启动 6/6 成功（含 wsl --shutdown 冷启），256-token decode 中位 86.5 -> 87.7 tok/s。
    "STRATA_ARENA_PIN_GIB": "14",
    "STRATA_PIN_BY_NEED": "1",
    # 2026-12-16：0.1.81 的 Blackwell 提速开关（262K 档实测，每次重启后 6~8 发）：
    #   STRATA_PF_MXFP8=1 + STRATA_PF_OWN_CHUNK=1：9.9K token prompt 预填充
    #     中位 ~2080 -> ~2260 tok/s（+8~9%），decode 不变。
    #   STRATA_PREFILL_WARM=0：跳过启动时 BF16/FP16 GEMM 预热（26–70 s），
    #     代价是前两次预填充各 +3~5 s，总启动 80~94 s -> ~64 s。
    # 未采纳：STRATA_SM120_UNMEASURED=1（单流无收益）；STRATA_PCIE_FAST_LINK=1
    #   （pcie_frac 到 1.00，decode −30%）。
    "STRATA_PF_MXFP8": "1",
    "STRATA_PF_OWN_CHUNK": "1",
    "STRATA_PREFILL_WARM": "0",
    # 0.1.89 起的 auto KV-spill 在 WSL 上 cudaHostRegister(mapped) 失败（issue #10942 仍 open），
    # 不关会 session_init failed；关掉即回落旧的 --kv-grow 弹性 KV 路径。
    "STRATA_KV_AUTO_RESIDENT": "0",
}

# 各档只差上下文长度。KV 布局与专家缓存策略五档统一（2026-12-10 起），
# 因为引擎的"全池热晋"（resident arena）本来就按整机内存算总量、按上下文让显存。
TIERS = {
    "32k": 32768,
    "64k": 65536,
    "128k": 131072,
    "262k": 262144,
    "512k": 524288,
    # 2026-12-14：第六档 1M。它不是前五档的线性延长，而是另一套 KV 布局，见 AGENTS §4.15。
    "1m": 1048576,
}

# KV 五档统一 k8v4（Key 保留 INT8 精确、Value 旋转后 Q4_0，816 B/cell）。
# 2026-12-09 曾按档分（128K=int8、512K=q4_0），那是"部分常驻池 + --kv-resident"时代的结论：
# 主机锁页 KV 要 5.16 GiB，只能砍精度才放得下。全池热晋下 k8v4 只要 3.98 GiB（512K），
# 省下的 1.18 GiB 正好让 16.25 GiB 全专家装得下，且 Key 仍是 INT8、比 q4_0 更准。
KV = {t: "k8v4" for t in TIERS}
# §1M：8 GB 显存装不下 k8v4 的 7.97 GiB KV，1M 档改用 q4_0 + 流式（见 AGENTS §4.15.1）。
KV["1m"] = "q4_0"
# --spec / --draft-conf 不写进 args：Control 0.1.98 的 drafting.apply 自动注入本卡默认（--spec 6、--draft-conf 0.35），
# args 里的值会被覆盖。要改只能写进 profile 顶层 "user_args"；2026-12-30 实测 spec4/spec8/conf0.55 均不优于默认（AGENTS §4.23）。

# 模型训练上下文只有 262,144，超过它必须开 RoPE 缩放。1M = 4 x 262,144。
ROPE = {"1m": ("yarn", "4")}

# 自适应换专家：五档统一 12 / 64 / 0.90。
# 32K 曾单独关掉（--adapt-every 0），当时在同一个 5 针 prompt 上反复跑测出 +5.2~6.6%——
# 路由天然收敛，静态缓存正好占优。换成 5 个不同主题的 8K prompt 后，关掉的命中率卡在
# 25% 不随请求更新（decode 中位 82.0），而 12 能爬到 70%+（85.6；64K 同配置 88.7）。
# 2026-12-10 改回 12，五档一致。依据是命中率，不是那 4.4%（小于噪声底）。

# 32K 加查表链：MTP 草稿后补最多 4 个查表草稿，窗口到 8。两次电池 +7.2%/+7.1%，指纹相同。
LOOKUP_CHAIN = {"32k"}

# 32K 显式打开会话缓存（--conversation-cache-mib 2048）。默认按空闲 RAM 自动判定，
# 本机判成 off（conversation cache off: not enough free RAM to park conversations），
# 于是会话切走再切回要全量重读：16K 对话 A→B→A，reused=0、TTFT 7.6/8.1 s。
# 显式 2048 后一个 16K 会话 park 约 284 MB，切回 restored 15987 token 只用 22–35 ms，
# TTFT 7.6 s -> 0.35 s（−95%），稳态预填充与解码不变。
# 精度：客户端完整回传（含 reasoning）时 restore 与全量重读 4/4 逐字相同；
# 客户端 strip reasoning 时多轮本来就不复现（不开缓存同样两次跑出不同答案）。
#
# 五档都显式定值，不靠"按空闲 RAM 自动判定"：本机同一个 512K profile 两次启动
# 给出不同结果（一次 off、一次 1024 MiB），判定依赖启动瞬间的空闲内存。
# 16K 对话 A→B→A 实测：262K 未开时 reused=0、切回 6.6 s；显式 1024 后 reused 16001、
# 切回 0.25–0.32 s。64K/128K/262K/512K 均两次 park（evictions=0）、restore 23–32 ms，
# 预填充与 content md5 不变（e3220366d5fb）。
CONV_CACHE = {"32k": "2048", "64k": "1024", "128k": "1024", "262k": "1024", "512k": "1024", "1m": "1024"}

# Control 0.1.100 的 vram_fit 会在 8 GB 卡、ctx>=128K 时自动注入 --kv-resident 20480（关掉 --kv-grow）；
# user_args 是 Control 唯一"用户设定值、fit 不改"的入口（vram_fit.fit_start: kv_fixed = "--kv-resident" in user_args）。
USER_ARGS = {
    "128k": ["--kv-resident", "0"],
    "262k": ["--kv-resident", "0"],
    "1m": ["--kv-resident", "20480"],
}

# 分档专用环境变量，与 COMMON_ENV 合并（同名覆盖）
_CPU_POOL_ON_E = {"STRATA_POOL_CORES": "8-23"}
TIER_ENV = {
    # 8 P-core + 16 E-core 的默认布局是「22 个 worker 铺满 1-22，host 在 0」：
    # 7 个 worker 落在 P 核、15 个落在 E 核，每个 token 的 CPU 份额要等最慢的 E 核 worker，
    # 而 host 线程、CUDA 驱动和 expert stager 又挤在少数 P 核上。
    # 把池整体挪到 E 核（8-23）、空出 0-7 后，解码稳定上一个台阶；只动线程落点，不动结果：
    #   32K +9%、64K +15%、128K +20%、262K +20%，预填充不变，5 针检索 5/5。
    # 512K 档无差（KV 溢出与页缓存压力占主导），保持默认布局。
    "32k": _CPU_POOL_ON_E,
    "64k": _CPU_POOL_ON_E,
    "128k": _CPU_POOL_ON_E,
    "262k": _CPU_POOL_ON_E,
    # 512K 档：3.98 GiB 锁页 KV + 10 GiB arena = 13.98 GiB 锁页总额；14 GiB 会让驱动拒绝 arena 锁页、
    # expert cache 0 槽、启动失败（embedding buffer failed）。10 GiB 下 1269 槽 / free 609 MiB。
    "512k": {"STRATA_ARENA_PIN_GIB": "10"},
}


def build(tier: str) -> dict:
    ctx = TIERS[tier]
    args = [
        "--pack", f"{MODELS}/pack-iq4-xs-40",
        "--native", f"{MODELS}/trunk-iq4-xs-40.gguf",
        "--native-dense-gguf", f"{MODELS}/trunk-iq4-xs-40.gguf",
        "--ple-gguf", f"{MODELS}/weights/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "--ple-io", "mmap",
        "--expert-profile", f"{MODELS}/expert-profile-iq4.bin",
        # auto：引擎按录完 CUDA Graph 后的剩余显存自己定槽数，KV 增长时还会让位。
        # 手写 1600 会让 8 GB 卡少用 200 槽（2026-12-10 实测）。
        "--expert-cache", "auto",
        "--prefill", "2048",
        "--max-context", str(ctx),
        "--kv", KV[tier],
        # 弹性 KV 必须单独存在：早前同时给 --kv-resident 与 --resident-budget-gib 时，
        # 引擎会静默打印 "--kv-grow is off"，这个参数从加上就没生效过。
        # §1M：1M 档的 KV 装不进显存，改用流式（整份 KV 在锁页内存、每层 20480 cells 常驻显存）。
        # --kv-grow 是"按需在显存里长"，两者互斥，1M 档只取后者。
        # §512K（2026-12-25）：512K 档的 k8v4 KV 整份 3.98 GiB，弹性 --kv-grow 在 483,328 tokens 报
        # no VRAM；改走 --kv-resident 20480 后 483,161 tokens 通过（预填充 1792 tok/s、decode 61.2）。
        # 锁页 KV 与 arena 共享额度，512K 档的 STRATA_ARENA_PIN_GIB 要降到 10（14 启动失败）。
        *(["--kv-resident", "20480"] if tier in ("512k", "1m") else ["--kv-grow"]),
        "--vram-reserve-mib", "544",   # 0.1.89 起：512 会让 262K 预填充块 6144→4096（−20%）；0.1.94 下 544 给 1510 槽 / free 613
        # 不写 --spec / --draft-conf：由 Control 按草稿器自动注入（本卡 6 / 0.35）。
        "--suffix-draft", "3",
        "--lookup-max-t", "8",
        *(["--lookup-chain", "4"] if tier in LOOKUP_CHAIN else []),
        "--draft-model", f"{MODELS}/dflash2-selector-q4.pack",
        # 0.1.76 的 dflash2 必须要草稿词表（0.1.73 不需要）
        "--mtp-draft-vocab", f"{STRATA}/terminal/data/draft_vocab.bin",
        "--prompt-cache-tail",
        *(["--conversation-cache-mib", CONV_CACHE[tier]] if tier in CONV_CACHE else []),
        # 只留 --ram-keep-gib，不给 --resident-budget-gib：一旦给了正数预算，引擎就走
        # "部分专家补集 + 其余读盘"，同时把 PCIe 异构分担与弹性 KV 一起锁死；
        # 不给则装 16.25 GiB 全专家常驻（日志 loaded 16.25 GiB、expert_file_reads=0）。
        # 2026-12-10 实测五档 decode：32K 107.7→133.4、64K 103.0→131.2、128K 92.5→127.4、
        # 262K 106.8→124.5、512K 37.7→102.4；关思考比 content 全文，四臂 9/9 逐字相同。
        "--ram-keep-gib", "2",
        "--adapt-every", "12",
        "--adapt-swaps", "64",
        "--adapt-decay", "0.90",
        # 训练上下文 262,144；1M 档是它的 4 倍，必须显式开 RoPE 缩放（引擎启动时会告警）。
        *(["--rope-scaling", ROPE[tier][0], "--rope-scale", ROPE[tier][1]] if tier in ROPE else []),
        "--vision",
    ]
    cfg = {
        "exe": f"{ENGINE}/strata",
        "args": args,
        "gpu": [0],
        "host": "127.0.0.1",
        "port": 18086,
        "env": {**COMMON_ENV, **TIER_ENV.get(tier, {})},
        "tokenizer": f"{MODELS}/pack-iq4-xs-40/tokenizer",
        "drafting": "dflash2",
        "log": f"{MODELS}/runtime/serve-{tier}.log",
        "model_name": f"Qwen4-35B-A3B-UD-IQ4_XS-DFlash2-{tier.upper()}",
        "dflash2": {
            "pack": f"{MODELS}/dflash2-selector-q4.pack",
            "family": "qwen4",
            "tap": "block-input",
        },
        "vision": {
            "exe": f"{ENGINE}/strata-vision",
            "mmproj": f"{MODELS}/vision/mmproj-BF16.gguf",
            "model": f"{MODELS}/trunk-iq4-xs-40.gguf",
            "threads": 12,
        },
        "backend": "cuda",
    }
    if tier in USER_ARGS:
        cfg["user_args"] = USER_ARGS[tier]
    return cfg


def main() -> None:
    for tier in TIERS:
        cfg = build(tier)
        path = OUT / f"run-{tier}.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{path.name}: context={TIERS[tier]:,} kv={KV[tier]} expert_cache=auto args={len(cfg['args'])}")


if __name__ == "__main__":
    main()
