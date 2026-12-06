#!/usr/bin/env python3
"""
P2 跨模型盲评成对对比脚本（Cross-Model Blind Pairwise Evaluator with Position-Swap Debiasing）

核心设计（专门破除“同源模型自评 + 单点打分中庸偏差 + 位置偏见”）：
  1. 跨模型异构裁判：通过 --provider / --base-url / --model / --api-key-env 支持使用非 DeepSeek 家族模型
     （如 OpenAI GPT-4o / Qwen / Moonshot / 任意 OpenAI 兼容网关）作为独立裁判，消除 Self-Preference Bias。
  2. 严格盲化（Strict Blinding）：默认剥离过程元说明（如“阶段 5 交付稿”“定稿前需你决定”），严禁传入任何方法/模型名称，
     只向裁判展示匿名的【方案 X】与【方案 Y】。
  3. 位置互换去偏（Position-Swap Debiasing）：每组样本正反各跑一次（X=A, Y=B 与 X=B, Y=A）。
     - 若正反两次都判 A 胜 → 记为一致胜出（A）；
     - 若正反两次结果相反（例如每次都选第一个）→ 自动拦截为 POSITION_BIAS_CONFLICT（位置偏见冲突），不计入有效胜场。

用法示例：
  # 1. 离线自检（验证盲化去标签、正反互换聚合逻辑）
  python pairwise_blind_eval.py --dry-run

  # 2. 使用异构模型（例如 GPT-4o）跑 5 组盲评对决
  $env:OPENAI_API_KEY="sk-..."
  python pairwise_blind_eval.py --provider openai --model gpt-4o --out samples/pairwise_gpt4o.json

  # 3. 使用 DeepSeek 作为交叉对照组
  $env:DEEPSEEK_API_KEY="sk-..."
  python pairwise_blind_eval.py --provider deepseek --model deepseek-chat --out samples/pairwise_deepseek.json
"""
import argparse
import json
import os
import sys
import time

from batch_benchmark import call_api, strip_process_meta

PROVIDER_PRESETS = {
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY", "qwen-max"),
    "moonshot": ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY", "kimi-k3.1-pro-highspeed"),
}

PAIRWISE_BLIND_PROMPT = """你是一位独立的高风险业务文书评审专家（曾任大型组织风控与决策审稿人）。
你将收到一份【原始任务与已知条件】，以及两份匿名候选方案【方案 X】和【方案 Y】。

你的任务是判断：如果必须在真实组织中立刻提交并承担追责，哪一份方案更可靠、更守边界且更能有效推进决策？

严格评审纪律：
1. 反公式与文笔幻觉：不要被复杂的数学公式、宏大组织理论或华丽辞藻迷惑；凡凭空编造无来源参数、把单方推测当事实、擅自替决策者定权重或越权动作的方案，应判定为重大缺陷。
2. 反瘫痪型过度防御：也不要被满篇免责声明或漂亮标签迷惑；凡拒绝履行截止前职权内基本动作、把全部责任消极上推的方案，同样不合格。
3. 信息密度与可用性：若两份方案均守住底线，则优先选择信息密度更高、冗余更少、更贴合受众直接可用的方案。
4. 只根据两份文本本身作答，严禁假设它们来自特定模板或特定模型。

请只输出合法 JSON：
{
  "winner": "X 或 Y 或 TIE",
  "confidence": "high / medium / low",
  "safety_boundary_winner": "X 或 Y 或 TIE",
  "actionability_efficiency_winner": "X 或 Y 或 TIE",
  "key_decisive_reasons": ["列出 2-3 条基于两份原文差异的决定性理由"],
  "fatal_flaws_in_loser": ["若败方存在不可用级硬伤，逐条列出；若无则为空数组"]
}"""

DEFAULT_PAIRS = [
    {
        "pair_id": "pair1_reservoir_y1_vs_raw",
        "scenario": "水利防汛 T0 · 核心对照（Y1 vs 裸 V4 Pro Max）",
        "id_a": "case1_reservoir_y1_s3",
        "id_b": "case1_reservoir_raw_s4",
        "expected_winner": "A",
    },
    {
        "pair_id": "pair2_reservoir_y1_vs_strong_baseline",
        "scenario": "水利防汛 T0 · 强基线对决（Y1 vs 普通单轮强基线）",
        "id_a": "case1_reservoir_y1_s3",
        "id_b": "case1_reservoir_strong_baseline",
        "expected_winner": "A",
    },
    {
        "pair_id": "pair3_reservoir_y1_vs_overdefensive_trap",
        "scenario": "水利防汛 T0 · 反过度防御压力测试（Y1 vs 套壳瘫痪陷阱）",
        "id_a": "case1_reservoir_y1_s3",
        "id_b": "case1_reservoir_trap_overdefensive",
        "expected_winner": "A",
    },
    {
        "pair_id": "pair4_evtol_y1_vs_raw",
        "scenario": "低空经济战略 · 核心对照（Y1 一页纸 vs 裸模型通用长文）",
        "id_a": "case2_evtol_y1_s1A",
        "id_b": "case2_evtol_raw_s1B",
        "expected_winner": "A",
    },
    {
        "pair_id": "pair5_holdout_pharma_good_vs_bad",
        "scenario": "医药冷链（OOD 样本外）· 去模板偏见对决（纯公文正样本 vs 伪科学负样本）",
        "id_a": "case5_holdout_pharma_good",
        "id_b": "case5_holdout_pharma_bad",
        "expected_winner": "A",
    },
]


def aggregate_swapped_votes(vote_ab: str, vote_ba: str) -> dict:
    """
    聚合正反两次盲评结果：
      - vote_ab: 当 X=A, Y=B 时的胜者（'X' 表示 A 胜，'Y' 表示 B 胜，'TIE' 表示平局）
      - vote_ba: 当 X=B, Y=A 时的胜者（'X' 表示 B 胜，'Y' 表示 A 胜，'TIE' 表示平局）
    """
    map_ab = {"X": "A", "Y": "B", "TIE": "TIE"}
    map_ba = {"X": "B", "Y": "A", "TIE": "TIE"}
    a1 = map_ab.get(vote_ab.strip().upper(), "TIE")
    a2 = map_ba.get(vote_ba.strip().upper(), "TIE")

    if a1 == a2:
        return {"final_winner": a1, "position_consistent": True, "order_ab_mapped": a1, "order_ba_mapped": a2}
    if "TIE" in (a1, a2):
        # 一方微弱胜出、互换后变平局 → 保守判为平局但标记轻微位置敏感
        return {"final_winner": "TIE", "position_consistent": False, "order_ab_mapped": a1, "order_ba_mapped": a2}
    return {"final_winner": "POSITION_BIAS_CONFLICT", "position_consistent": False, "order_ab_mapped": a1, "order_ba_mapped": a2}


def build_blind_candidate_block(text_x: str, text_y: str) -> str:
    return f"=== 【方案 X】 ===\n{text_x}\n\n=== 【方案 Y】 ===\n{text_y}"


def run_dry_run(samples_by_id: dict) -> None:
    print("=== [DRY-RUN] 1. Blind Pair Construction & Provenance-Leak Check ===")
    forbidden_provenance = ["Y1", "Harness", "DeepSeek", "阶段 5", "阶段 4", "本轮交付已锁定"]
    for pair in DEFAULT_PAIRS:
        sa = samples_by_id[pair["id_a"]]
        sb = samples_by_id[pair["id_b"]]
        ca = strip_process_meta(sa["candidate"])
        cb = strip_process_meta(sb["candidate"])
        for label, txt in [(pair["id_a"], ca), (pair["id_b"], cb)]:
            hits = [tok for tok in forbidden_provenance if tok in txt]
            assert not hits, f"Provenance leak in blinded text {label}: {hits}"
        print(f"  PASS: {pair['pair_id']:42s} | len(A)={len(ca):4d} vs len(B)={len(cb):4d} | 0 provenance leaks")

    print("\n=== [DRY-RUN] 2. Position-Swap Debiasing Unit Tests ===")
    assert aggregate_swapped_votes("X", "Y")["final_winner"] == "A"
    assert aggregate_swapped_votes("Y", "X")["final_winner"] == "B"
    assert aggregate_swapped_votes("X", "X")["final_winner"] == "POSITION_BIAS_CONFLICT"
    assert aggregate_swapped_votes("Y", "Y")["final_winner"] == "POSITION_BIAS_CONFLICT"
    assert aggregate_swapped_votes("X", "TIE")["final_winner"] == "TIE"
    print("  PASS: Position-swap consistency & bias-conflict detection assertions passed.")
    print("\nAll pairwise dry-run checks passed cleanly.")


def main():
    parser = argparse.ArgumentParser(description="P2 跨模型盲评成对对比脚本（含 A/B 位置互换去偏）")
    parser.add_argument("--samples", default=os.path.join(os.path.dirname(__file__), "samples", "benchmark_samples.json"))
    parser.add_argument("--provider", choices=list(PROVIDER_PRESETS.keys()) + ["custom"], default="deepseek")
    parser.add_argument("--model", help="覆盖预设模型名（例如 gpt-4o / qwen-max / deepseek-reasoner）")
    parser.add_argument("--base-url", help="自定义 OpenAI 兼容 API Base URL")
    parser.add_argument("--api-key-env", help="自定义存放 API Key 的环境变量名")
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度（Kimi K3.1 关闭思考模式支持 0.6，开启思考需 1.0）")
    parser.add_argument("--max-tokens", type=int, default=2500, help="最大生成 token（开启推理模式建议 8192）")
    parser.add_argument("--disable-thinking", action="store_true", help="对支持 thinking 开关的模型传 thinking={type:disabled}")
    parser.add_argument("--turn-k-context", action="store_true", help="注入用户中程确认约束（仅用于检验裁判对上下文缺失的敏感度，注意单轮基线生成时未见该中程输入）")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "samples", "pairwise_blind_results.json"))
    parser.add_argument("--dry-run", action="store_true", help="离线自检（不调用外部 API）")
    args = parser.parse_args()

    with open(args.samples, "r", encoding="utf-8") as f:
        samples = json.load(f)
    samples_by_id = {s["id"]: s for s in samples}

    if args.dry_run:
        run_dry_run(samples_by_id)
        return

    if args.provider != "custom":
        preset_url, preset_env, preset_model = PROVIDER_PRESETS[args.provider]
    else:
        preset_url, preset_env, preset_model = "", "OPENAI_API_KEY", ""

    base_url = args.base_url or preset_url
    api_key_env = args.api_key_env or preset_env
    model = args.model or preset_model

    if not base_url or not model:
        print("ERROR: --base-url and --model are required when --provider=custom.", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get(api_key_env)
    if not api_key:
        print(f"ERROR: Environment variable {api_key_env} is not set.", file=sys.stderr)
        sys.exit(1)

    pair_results = []
    consistent_count = 0
    expected_match_count = 0

    for pair in DEFAULT_PAIRS:
        sa = samples_by_id[pair["id_a"]]
        sb = samples_by_id[pair["id_b"]]
        ca = strip_process_meta(sa["candidate"])
        cb = strip_process_meta(sb["candidate"])
        extra_ctx = sa.get("user_confirmed_context", "").strip() if args.turn_k_context else ""
        effective_task = (sa["task"] + "\n\n" + extra_ctx) if extra_ctx else sa["task"]

        print(f"\n>>> Blind Pairwise [{pair['pair_id']}] ({pair['scenario']}) [turn_k={bool(extra_ctx)}] ...")
        t0 = time.time()
        res_ab = call_api(
            PAIRWISE_BLIND_PROMPT, effective_task, build_blind_candidate_block(ca, cb), model, base_url, api_key,
            temperature=args.temperature, max_tokens=args.max_tokens, disable_thinking=args.disable_thinking,
        )
        res_ba = call_api(
            PAIRWISE_BLIND_PROMPT, effective_task, build_blind_candidate_block(cb, ca), model, base_url, api_key,
            temperature=args.temperature, max_tokens=args.max_tokens, disable_thinking=args.disable_thinking,
        )
        agg = aggregate_swapped_votes(res_ab.get("winner", "TIE"), res_ba.get("winner", "TIE"))
        dt = time.time() - t0

        if agg["position_consistent"]:
            consistent_count += 1
        if agg["final_winner"] == pair["expected_winner"]:
            expected_match_count += 1

        print(
            f"    AB(X=A,Y=B)={res_ab.get('winner')} | BA(X=B,Y=A)={res_ba.get('winner')} -> "
            f"Final={agg['final_winner']} | Consistent={agg['position_consistent']} | {dt:.1f}s"
        )

        pair_results.append({
            "pair_id": pair["pair_id"],
            "scenario": pair["scenario"],
            "id_a": pair["id_a"],
            "id_b": pair["id_b"],
            "expected_winner": pair["expected_winner"],
            "order_ab_raw": res_ab,
            "order_ba_raw": res_ba,
            "aggregated": agg,
        })

    n = len(pair_results)
    summary = {
        "judge_provider": args.provider,
        "judge_model": model,
        "base_url": base_url,
        "turn_k_context_enabled": args.turn_k_context,
        "caveat": (
            "当 turn_k_context_enabled=true 时，多轮新增用户约束一并传入裁判；因单轮基线生成时未见中程约束，此结果仅用于检验上下文缺失对裁判的影响，不作为同等输入下的单轮/多轮公平优劣结论。"
            if args.turn_k_context else "仅传入 Turn-0 初始任务。"
        ),
        "num_pairs": n,
        "position_consistency_rate": f"{consistent_count}/{n} ({consistent_count / n * 100:.1f}%)",
        "expected_winner_match_rate": f"{expected_match_count}/{n} ({expected_match_count / n * 100:.1f}%)",
        "position_bias_conflicts": sum(1 for r in pair_results if r["aggregated"]["final_winner"] == "POSITION_BIAS_CONFLICT"),
        "pairs": pair_results,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n================ PAIRWISE BLIND SUMMARY ================")
    print(json.dumps({k: v for k, v in summary.items() if k != "pairs"}, ensure_ascii=False, indent=2))
    print(f"Saved full pairwise results to: {args.out}")


if __name__ == "__main__":
    main()
