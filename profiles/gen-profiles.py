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

ENGINE = os.environ.get("STRATA_ENGINE_DIR") or os.path.expanduser("~/qwen4-engine/0.1.77")

# 与引擎内置数值相关的常量，其余留空走引擎默认
COMMON_ENV = {
    "STRATA_NO_ARENA_THP": "1",
    "STRATA_DF2_HEAD": "native",
    "STRATA_PREFILL_LAYER_MAJOR": "1",
    "STRATA_PREFILL_LM_R": "vram",
    # 分层预填充的超级块：一次过层的 token 数。块越大，同一批专家只需从 RAM/SSD 流一次，
    # 减少重复搬运。实测 23 万 token 预填充 6144 -> 16384：1518 -> 2028 tok/s（+34%），
    # 64K +17%、128K +31%、262K +23%，显存占用不变，解码不受影响。
    "STRATA_PREFILL_LM_TOKENS": "16384",
    "STRATA_PREFILL_LM_MARGIN_MIB": "112",
    "STRATA_PF_FUSED": "0",
    "STRATA_RESIDENT_PIN": "0",
    "STRATA_PF_HC_REGION": "1",
    "STRATA_EMB_REUSE_ACCOUNT": "1",
    # 0.1.77 的二进制里没有 STAGE_REUSE 这个名字（全串搜索零命中），这条一直在空转。
    # 它是 issue #8802 的开关名：第三方补丁，RTX 4070 Laptop 8GB + WSL2 同款机器上
    # 16K 预填充 −21% 时间、512K 的 KV PCIe 搬运 −66%，输出逐字相同，但没合进上游。
    # 留着是为了将来打那个补丁时不用再改配置；在当前引擎上设不设都一样。
    "STRATA_QSA_STAGE_REUSE": "1",
    # 0.1.73 上这个参数能 +20%（1536 -> 1823）；0.1.76 分层预填充路径下实测无效
    # （NT=8 与 NT=32 在 32K/512K 两档都是 1327-1536 无规律），保留只为回滚兼容。
    "STRATA_PREFILL_CPU_SHARE_NT": "32",
    # 混合 P/E 核（8P+16E）上，"静态行切片 + L3 预取"同时开会互相拖累：
    # 快核等慢核，实测解码 66-80 -> 86-102 tok/s（+31%），检索仍 5/5。
    # 上游 PR #8693 让 STATIC=0 与 L3_PF=1 可以共存；官方 0.1.76 尚未合并，这里两个都关。
    "STRATA_POOL_STATIC": "0",
    "STRATA_L3_PF": "0",
}

# tier: (max_context, kv_resident 或 None, resident_budget_gib, expert_cache)
TIERS = {
    "32k": (32768, None, "14.5", 1600),
    # 64K: KV 约 720 MB，32K 档的显存余量放不下全部，改走 --kv-resident 20480
    # （20480 cell 留显存 + 其余溢出到锁页内存），实测比 32K 慢约 10-15%
    "64k": (65536, 20480, "14", 1600),
    "128k": (131072, 20480, "13", 1000),
    # 262K: 介于 128K 与 512K 之间，KV 约 2.4 GiB 溢出到锁页内存
    "262k": (262144, 20480, "13",   1400),
    "512k": (524288, 32768, "10.5", 1000),
}

# 分档的 KV 类型与草稿窗口（2026-12-09 在 0.1.77 上交替 A/B 得出，见 README 3.5）
KV = {"32k": "k8v4", "64k": "k8v4", "128k": "int8", "262k": "k8v4", "512k": "q4_0"}
SPEC = {"32k": "6", "64k": "6", "128k": "6", "262k": "6", "512k": "4"}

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
# 其他档不开：64K 会话 park 一次要 ~2.5 GB KV，2048 装不下只会 skip parking。
CONV_CACHE = {"32k": "2048"}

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
}


def build(tier: str) -> dict:
    ctx, kvres, budget, cache = TIERS[tier]
    args = [
        "--pack", f"{MODELS}/pack-iq4-xs-40",
        "--native", f"{MODELS}/trunk-iq4-xs-40.gguf",
        "--native-dense-gguf", f"{MODELS}/trunk-iq4-xs-40.gguf",
        "--ple-gguf", f"{MODELS}/weights/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "--ple-io", "mmap",
        "--expert-profile", f"{MODELS}/expert-profile-iq4.bin",
        "--expert-cache", str(cache),
        "--prefill", "2048",
        "--max-context", str(ctx),
        # 512K 档 KV 压力最大，k8v4 让每块小 23%：实测长上下文 14.1 -> 17.0 tok/s
        # 512K 档 KV 对半砍（q4_0，Hadamard 旋转 4-bit）：KV 在显存和锁页内存里都减半，
        # 多出来的页面缓存能放更多专家。实测 230K 上下文：解码中位 25 -> 47，预填充 1471 -> 1535。
        # 10 针（含 5 个六位数字）10/10，与 k8v4 一致。262K 及以下预填充代价更大，保持 int8。
        # KV 类型按档实测（2026-12-09，0.1.77，10 针全 10/10）：
        # 32K int8 88.4 / k8v4 103.7；128K int8 95.3 / k8v4 90.4；262K int8 60.6 / k8v4 92.6；
        # 512K 只能用 q4_0（KV 体积减半，否则锁页内存放不下）。
        "--kv", KV[tier],
    ]
    if kvres:
        args += ["--kv-resident", str(kvres), "--kv-grow"]
    args += [
        "--vram-reserve-mib", "512",
        # 最优草稿窗口随引擎反转：0.1.73 是 2、0.1.76 是 4、0.1.77 是 6（= 8GB Blackwell 的 draft-cap）。
        # 512K 例外：spec4 中位 59.5 对 spec6 39.4（四对四）。
        "--spec", SPEC[tier],
        "--suffix-draft", "3",
        "--lookup-max-t", "8",
        *(["--lookup-chain", "4"] if tier in LOOKUP_CHAIN else []),
        "--draft-model", f"{MODELS}/dflash2-selector-q4.pack",
        # 0.1.76 的 dflash2 必须要草稿词表（0.1.73 不需要）
        "--mtp-draft-vocab", f"{STRATA}/terminal/data/draft_vocab.bin",
        "--draft-conf", "0.55",
        "--prompt-cache-tail",
        *(["--conversation-cache-mib", CONV_CACHE[tier]] if tier in CONV_CACHE else []),
        "--ram-keep-gib", "2",
        "--resident-budget-gib", budget,
        "--adapt-every", "12",
        "--adapt-swaps", "64",
        "--adapt-decay", "0.90",
        "--vision",
    ]
    return {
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


def main() -> None:
    for tier in TIERS:
        cfg = build(tier)
        path = OUT / f"run-{tier}.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ctx, kvres, budget, cache = TIERS[tier]
        print(f"{path.name}: context={ctx:,} kv_resident={kvres or 0} "
              f"resident={budget}GiB expert_cache={cache} args={len(cfg['args'])}")


if __name__ == "__main__":
    main()
