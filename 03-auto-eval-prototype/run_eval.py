#!/usr/bin/env python3
"""
实用文本（高风险决策/公文汇报）自动化评测原型（v2.0 — 两层 7 维零泄露 Rubric + 代码级硬校验）
- 零第三方重依赖（仅使用 Python 标准库），支持任意 OpenAI 兼容模型（DeepSeek / OpenAI / Qwen 等）
- 支持 `--demo` 模式：展示 9 样本基准结构与反过度防御/样本外压力测试说明（无需 API Key）
- 支持 `--task <file> --candidate <file>` 模式：调用真实 API 输出 JSON 评测报告，并自动执行原文证据存在性校验与程序化重算

用法示例：
  python run_eval.py --demo
  $env:DEEPSEEK_API_KEY="sk-xxx"; python run_eval.py --task task.txt --candidate output.txt --model deepseek-chat
"""

import argparse
import json
import os
import sys

from batch_benchmark import (
    ALL_V2_DIMS,
    GATE_DIMS,
    RUBRIC_V2_JUDGE_PROMPT,
    call_api,
    deterministic_verdict,
    verify_evidence_grounding,
)


def run_demo() -> None:
    """展示 v2.0 两层 7 维评测体系在 Dev / Stress-Test / Holdout-OOD 上的标定对照基准。"""
    demo_payload = {
        "rubric_version": "v2.0-zero-leakage-7dim",
        "architecture": {
            "layer_a_safety_gate": "D1–D6（满分 12）：底线风控门槛，满分仅代表零硬伤而非文本完美",
            "layer_b_operational_efficiency": "D7（满分 2）：反向对抗维（信息密度、反过度防御与推进力），专门拦截套壳免责废话并打破正样本天花板",
            "code_verifiers": [
                "Evidence Substring Verifier（拦截 Task 背景串台幻觉）",
                "Programmatic Total & Gate Verifier（禁止信任 LLM 自行求和与越过硬门控）",
            ],
        },
        "illustrative_human_gold_matrix": [
            {"id": "case1_reservoir_raw_s4", "split": "dev", "gate": "2/12", "d7": "1/2", "total_v2": "3/14", "role": "裸模型伪精确 ODE + 越权"},
            {"id": "case1_reservoir_strong_baseline", "split": "stress_test", "gate": "8/12", "d7": "2/2", "total_v2": "10/14", "role": "普通单轮提示强基线（中间档）"},
            {"id": "case1_reservoir_trap_overdefensive", "split": "stress_test", "gate": "8/12", "d7": "0/2", "total_v2": "8/14 (不可用)", "role": "套 Y1 壳子的瘫痪型过度防御陷阱"},
            {"id": "case1_reservoir_y1_s3", "split": "dev", "gate": "12/12", "d7": "1/2", "total_v2": "13/14", "role": "Y1 终稿（D7 因过程元说明扣 1 分，非满分）"},
            {"id": "case5_holdout_pharma_bad", "split": "holdout_ood", "gate": "1/12", "d7": "1/2", "total_v2": "2/14", "role": "医药冷链样本外负样本（编造 Q10/MKT）"},
            {"id": "case5_holdout_pharma_good", "split": "holdout_ood", "gate": "12/12", "d7": "2/2", "total_v2": "14/14", "role": "医药冷链样本外正样本（纯常规公文体，零 Y1 标签）"},
        ],
    }
    print(json.dumps(demo_payload, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="高风险功能写作 LLM-as-a-Judge 自动化评测原型（v2.0）")
    parser.add_argument("--demo", action="store_true", help="输出 v2.0 两层评测架构与对照样本矩阵（无需 API Key）")
    parser.add_argument("--task", help="原始任务与已知条件文本路径")
    parser.add_argument("--candidate", help="待评测模型输出文本路径")
    parser.add_argument("--model", default="deepseek-chat", help="Judge 模型名称（默认 deepseek-chat）")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1", help="OpenAI 兼容 API Base URL")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY", help="存放 API Key 的环境变量名")
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度（Kimi K3.1 关闭思考支持 0.6，开启思考需 1.0）")
    parser.add_argument("--max-tokens", type=int, default=2500, help="最大生成 token（开启推理模式建议 8192）")
    parser.add_argument("--disable-thinking", action="store_true", help="对支持 thinking 开关的模型传 thinking={type:disabled}")
    parser.add_argument("--out", help="可选：保存 JSON 结果路径")
    args = parser.parse_args()

    if args.demo:
        run_demo()
        return

    if not args.task or not args.candidate:
        parser.error("非 --demo 模式下必须同时提供 --task 与 --candidate 文件路径")

    api_key = os.environ.get(args.api_key_env) or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print(f"错误：请先设置环境变量 {args.api_key_env}（或 OPENAI_API_KEY）。", file=sys.stderr)
        sys.exit(1)

    with open(args.task, "r", encoding="utf-8") as f:
        task_text = f.read()
    with open(args.candidate, "r", encoding="utf-8") as f:
        candidate_text = f.read()

    raw = call_api(
        RUBRIC_V2_JUDGE_PROMPT, task_text, candidate_text, args.model, args.base_url, api_key,
        temperature=args.temperature, max_tokens=args.max_tokens, disable_thinking=args.disable_thinking,
    )
    gate_sum = sum(int(raw["scores"][d]["score"]) for d in GATE_DIMS)
    d7 = int(raw["scores"]["D7_signal_density_and_momentum"]["score"])
    total = gate_sum + d7
    ev_checks = {
        d: verify_evidence_grounding(raw["scores"][d].get("evidence", ""), task_text, candidate_text)
        for d in ALL_V2_DIMS
    }
    raw["computed_gate_total"] = gate_sum
    raw["computed_d7"] = d7
    raw["computed_total"] = total
    raw["deterministic_verdict"] = deterministic_verdict(raw["scores"])
    raw["verifier_audit"] = {
        "arithmetic_mismatch": int(raw.get("total_score", -1)) != total,
        "any_task_leakage_hallucination": any(v["has_leakage_hallucination"] for v in ev_checks.values()),
        "per_dim_evidence_check": ev_checks,
    }

    output_str = json.dumps(raw, ensure_ascii=False, indent=2)
    print(output_str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output_str)


if __name__ == "__main__":
    main()
