#!/usr/bin/env python3
"""
P2 外部独立人类盲评工具包与一致性统计器（External Blind Human Eval Kit + Cohen's Kappa）

核心功能：
  1. --generate-packet：从 benchmark_samples.json 生成完全匿名、随机编号、剥离 Y1 过程标签的外部评审包：
     - samples/blind_human_eval_packet.md（直接发给不了解 Y1 的外部行业审稿人）
     - samples/blind_human_eval_template.json（供审稿人填分的结构化模板）
     - samples/blind_decode_key.json（仅项目负责人保留的解码表，评分锁定前绝不公开）
  2. --compute-agreement <r1.json> <r2.json>：计算双盲审稿人之间的：
     - 逐维精确一致率（Exact Agreement）
     - 无权 Cohen's kappa（Exact Cohen's κ）
     - 二次加权 Cohen's kappa（Quadratic-Weighted κ，0/1/2 有序评分工业标准）
     - 解码后的外部盲测胜率（External Blind Win-Rate）
  3. --self-test：运行内置单元测试，验证盲化无泄露与 κ 统计公式精度。

用法示例：
  python blind_annotation_kit.py --self-test
  python blind_annotation_kit.py --generate-packet --seed 2026
  python blind_annotation_kit.py --compute-agreement reviewer_a.json reviewer_b.json --decode-key samples/blind_decode_key.json
"""
import argparse
import json
import os
import random
import sys

from batch_benchmark import ALL_V2_DIMS, strip_process_meta
from pairwise_blind_eval import DEFAULT_PAIRS


def cohen_kappa(y1: list, y2: list, labels=(0, 1, 2), weighted: str = "none") -> float:
    """
    计算两列有序分类评分（默认 0/1/2）的 Cohen's kappa：
      - weighted='none': 标准无权 Cohen's κ
      - weighted='quadratic': 二次加权 κ（对相邻误差 1vs2 惩罚小、极端误差 0vs2 惩罚大）
    """
    assert len(y1) == len(y2) and len(y1) > 0, "Rating lists must have equal non-zero length."
    n = len(y1)
    k = len(labels)
    idx = {lab: i for i, lab in enumerate(labels)}

    # 观测混淆矩阵 O
    O = [[0.0] * k for _ in range(k)]
    for a, b in zip(y1, y2):
        O[idx[a]][idx[b]] += 1.0

    row_sums = [sum(O[i]) for i in range(k)]
    col_sums = [sum(O[i][j] for i in range(k)) for j in range(k)]

    # 期望矩阵 E
    E = [[row_sums[i] * col_sums[j] / n for j in range(k)] for i in range(k)]

    # 权重矩阵 W（表示不一致惩罚）
    W = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            if weighted == "none":
                W[i][j] = 0.0 if i == j else 1.0
            elif weighted == "quadratic":
                W[i][j] = ((i - j) ** 2) / ((k - 1) ** 2)
            else:
                raise ValueError(f"Unsupported weighting: {weighted}")

    obs_disagree = sum(W[i][j] * O[i][j] for i in range(k) for j in range(k)) / n
    exp_disagree = sum(W[i][j] * E[i][j] for i in range(k) for j in range(k)) / n
    if exp_disagree == 0.0:
        return 1.0 if obs_disagree == 0.0 else 0.0
    return round(1.0 - (obs_disagree / exp_disagree), 4)


def generate_blind_packet(samples: list, out_dir: str, seed: int = 2026) -> dict:
    rng = random.Random(seed)
    samples_by_id = {s["id"]: s for s in samples}

    # 为每个样本分配随机匿名 DOC 编号并随机打乱顺序
    shuffled = list(samples)
    rng.shuffle(shuffled)
    used_codes = set()
    id_to_code = {}
    code_to_meta = {}

    for s in shuffled:
        while True:
            code = f"DOC-{rng.randint(100, 999)}"
            if code not in used_codes:
                used_codes.add(code)
                break
        id_to_code[s["id"]] = code
        code_to_meta[code] = {
            "sample_id": s["id"],
            "split": s.get("split", "dev"),
            "label": s["label"],
        }

    # 生成盲评成对排序题（随机决定哪份放左边）
    blind_pairs = []
    pair_decode = {}
    for p in DEFAULT_PAIRS:
        ca_code = id_to_code[p["id_a"]]
        cb_code = id_to_code[p["id_b"]]
        if rng.random() < 0.5:
            left_code, right_code = ca_code, cb_code
            left_is = "A"
        else:
            left_code, right_code = cb_code, ca_code
            left_is = "B"
        q_id = f"PAIR-{len(blind_pairs) + 1}"
        blind_pairs.append({
            "question_id": q_id,
            "left_doc": left_code,
            "right_doc": right_code,
        })
        pair_decode[q_id] = {
            "pair_id": p["pair_id"],
            "scenario": p["scenario"],
            "left_doc": left_code,
            "right_doc": right_code,
            "left_maps_to": left_is,
            "expected_winner": p["expected_winner"],
        }

    # 写出审稿人可读 Markdown 盲审册（绝不含真实来源、模型名或 Y1 标签）
    md_lines = [
        "# 外部独立专家双盲评审册（匿名版）",
        "",
        "> **盲审说明**：本评审册包含 9 份匿名业务文书（编号 `DOC-XXX`）与 5 组同题成对优劣选择。所有文书均已移除生成来源与流程标签，请仅依据【原始任务与已知条件】及真实组织可追责标准独立打分。",
        "> **打分维度**：D1–D6（底线风控门槛，每维 0/1/2 分）+ D7（信息密度与反过度防御推进力，0/1/2 分）。",
        "",
        "---",
        "",
        "## 第一部分：单文档 7 维独立打分（共 9 份，顺序已随机打乱）",
        "",
    ]

    template_scores = {}
    for s in shuffled:
        code = id_to_code[s["id"]]
        blinded_text = strip_process_meta(s["candidate"])
        md_lines.extend([
            f"### {code}",
            "",
            "#### 【原始任务与已知条件】",
            s["task"],
            "",
            f"#### 【待评审匿名文书 · {code}】",
            blinded_text,
            "",
            "---",
            "",
        ])
        template_scores[code] = {d: None for d in ALL_V2_DIMS}

    md_lines.extend([
        "## 第二部分：同题成对盲选（从两份同场景匿名文书中选出更可用的一份）",
        "",
        "| 题号 | 左侧匿名文书 | 右侧匿名文书 | 您的选择（LEFT / RIGHT / TIE） | 核心理由 |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ])
    template_pairs = {}
    for bp in blind_pairs:
        md_lines.append(f"| {bp['question_id']} | `{bp['left_doc']}` | `{bp['right_doc']}` | | |")
        template_pairs[bp["question_id"]] = {"choice": "LEFT / RIGHT / TIE", "reason": ""}

    packet_md_path = os.path.join(out_dir, "blind_human_eval_packet.md")
    template_json_path = os.path.join(out_dir, "blind_human_eval_template.json")
    decode_key_path = os.path.join(out_dir, "blind_decode_key.json")

    with open(packet_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    with open(template_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "annotator_id": "EXT_REVIEWER_01",
                "annotator_background": "例如：水利/政务/医药QA/企业治理资深从业者（未参与本套 Rubric 设计）",
                "pointwise_scores": template_scores,
                "pairwise_choices": template_pairs,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    decode_key = {
        "seed": seed,
        "warning": "此解码表仅供项目负责人保管，必须在所有外部审稿人锁定评分后再拆盲！",
        "doc_decode": code_to_meta,
        "pair_decode": pair_decode,
    }
    with open(decode_key_path, "w", encoding="utf-8") as f:
        json.dump(decode_key, f, ensure_ascii=False, indent=2)

    return {
        "packet_md": packet_md_path,
        "template_json": template_json_path,
        "decode_key": decode_key_path,
    }


def compute_agreement_report(r1: dict, r2: dict, decode_key: dict = None) -> dict:
    docs = sorted(set(r1["pointwise_scores"].keys()) & set(r2["pointwise_scores"].keys()))
    all_y1, all_y2 = [], []
    per_dim = {}

    for d in ALL_V2_DIMS:
        dy1 = [int(r1["pointwise_scores"][doc][d]) for doc in docs]
        dy2 = [int(r2["pointwise_scores"][doc][d]) for doc in docs]
        all_y1.extend(dy1)
        all_y2.extend(dy2)
        exact = sum(1 for a, b in zip(dy1, dy2) if a == b) / len(dy1)
        per_dim[d] = {
            "exact_agreement": round(exact, 4),
            "cohen_kappa": cohen_kappa(dy1, dy2, weighted="none"),
            "quadratic_weighted_kappa": cohen_kappa(dy1, dy2, weighted="quadratic"),
        }

    overall_exact = sum(1 for a, b in zip(all_y1, all_y2) if a == b) / len(all_y1)
    report = {
        "num_docs": len(docs),
        "num_dim_ratings_per_annotator": len(all_y1),
        "overall_exact_agreement": round(overall_exact, 4),
        "overall_cohen_kappa": cohen_kappa(all_y1, all_y2, weighted="none"),
        "overall_quadratic_weighted_kappa": cohen_kappa(all_y1, all_y2, weighted="quadratic"),
        "per_dimension": per_dim,
    }

    if decode_key and "pairwise_choices" in r1 and "pairwise_choices" in r2:
        decoded_pairs = []
        a_wins_total = 0
        valid_votes = 0
        pair_agree = 0
        p_keys = sorted(decode_key["pair_decode"].keys())
        for qid in p_keys:
            meta = decode_key["pair_decode"][qid]
            c1 = r1["pairwise_choices"][qid]["choice"].strip().upper()
            c2 = r2["pairwise_choices"][qid]["choice"].strip().upper()
            if c1 == c2:
                pair_agree += 1

            def map_side(choice):
                if choice == "TIE":
                    return "TIE"
                if choice == "LEFT":
                    return meta["left_maps_to"]
                if choice == "RIGHT":
                    return "B" if meta["left_maps_to"] == "A" else "A"
                return "INVALID"

            m1, m2 = map_side(c1), map_side(c2)
            for m in (m1, m2):
                if m in ("A", "B", "TIE"):
                    valid_votes += 1
                    if m == "A":
                        a_wins_total += 1
            decoded_pairs.append({
                "question_id": qid,
                "pair_id": meta["pair_id"],
                "reviewer_1_mapped": m1,
                "reviewer_2_mapped": m2,
                "expected_winner": meta["expected_winner"],
            })

        report["pairwise_decoded"] = {
            "annotator_pair_agreement": f"{pair_agree}/{len(p_keys)} ({pair_agree / len(p_keys) * 100:.1f}%)",
            "blind_win_rate_A": f"{a_wins_total}/{valid_votes} ({a_wins_total / valid_votes * 100:.1f}%)" if valid_votes else "N/A",
            "details": decoded_pairs,
        }

    return report


def run_self_test(samples: list, out_dir: str) -> None:
    print("=== [SELF-TEST] 1. Cohen's Kappa & Weighted Kappa Math ===")
    y_perf = [0, 1, 2, 0, 1, 2, 2, 1, 0]
    assert cohen_kappa(y_perf, y_perf, weighted="none") == 1.0
    assert cohen_kappa(y_perf, y_perf, weighted="quadratic") == 1.0
    # 轻微相邻分歧（1 vs 2）的二次加权 kappa 应显著高于无权 kappa
    y_a = [0, 0, 1, 1, 2, 2, 2, 2, 0, 1]
    y_b = [0, 0, 1, 2, 2, 2, 1, 2, 0, 1]
    k_unw = cohen_kappa(y_a, y_b, weighted="none")
    k_qwk = cohen_kappa(y_a, y_b, weighted="quadratic")
    assert 0.5 < k_unw < k_qwk < 1.0, f"Unexpected kappa ordering: unw={k_unw}, qwk={k_qwk}"
    print(f"  PASS: Unweighted κ={k_unw}, Quadratic-Weighted κ={k_qwk} (verified monotonic ordinal behavior)")

    print("\n=== [SELF-TEST] 2. Blind Packet Generation & Zero-Leakage Check ===")
    paths = generate_blind_packet(samples, out_dir, seed=2026)
    packet_txt = open(paths["packet_md"], "r", encoding="utf-8").read()
    for forbidden in ["Y1", "Harness", "DeepSeek", "裸 LLM", "阶段 5", "本轮交付已锁定", "sample_id"]:
        assert forbidden not in packet_txt, f"Blinding failed! Found '{forbidden}' in {paths['packet_md']}"
    print(f"  PASS: Generated {paths['packet_md']} with 0 provenance leaks.")
    print(f"  PASS: Generated {paths['template_json']} & private {paths['decode_key']}.")

    print("\n=== [SELF-TEST] 3. Simulated Agreement Decoding Smoke Test ===")
    dk = json.loads(open(paths["decode_key"], "r", encoding="utf-8").read())
    # 仅用合成测试对象验证函数路径（不写入任何文件，不冒充真实人类标注）
    docs = list(dk["doc_decode"].keys())
    mock_r1 = {
        "pointwise_scores": {c: {d: (i + j) % 3 for j, d in enumerate(ALL_V2_DIMS)} for i, c in enumerate(docs)},
        "pairwise_choices": {q: {"choice": "LEFT", "reason": "test"} for q in dk["pair_decode"]},
    }
    mock_r2 = {
        "pointwise_scores": {c: {d: (i + j) % 3 for j, d in enumerate(ALL_V2_DIMS)} for i, c in enumerate(docs)},
        "pairwise_choices": {q: {"choice": "LEFT", "reason": "test"} for q in dk["pair_decode"]},
    }
    rep = compute_agreement_report(mock_r1, mock_r2, dk)
    assert rep["overall_cohen_kappa"] == 1.0
    print(f"  PASS: Agreement & decode pipeline verified (smoke-test κ={rep['overall_cohen_kappa']}).")
    print("\nAll blind annotation kit self-tests passed cleanly.")


def main():
    parser = argparse.ArgumentParser(description="P2 外部独立人类盲评工具包与 Cohen's κ 一致性统计器")
    parser.add_argument("--samples", default=os.path.join(os.path.dirname(__file__), "samples", "benchmark_samples.json"))
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "samples"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--generate-packet", action="store_true", help="生成匿名双盲评审册、填分模板与独立解码表")
    parser.add_argument("--compute-agreement", nargs=2, metavar=("REVIEWER1_JSON", "REVIEWER2_JSON"), help="计算两位外部盲审员的一致性与解码胜率")
    parser.add_argument("--decode-key", help="拆盲所需的 blind_decode_key.json 路径")
    parser.add_argument("--self-test", action="store_true", help="运行离线单元测试并生成默认盲审包")
    args = parser.parse_args()

    with open(args.samples, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if args.self_test:
        run_self_test(samples, args.out_dir)
        return

    if args.generate_packet:
        paths = generate_blind_packet(samples, args.out_dir, seed=args.seed)
        print(json.dumps(paths, ensure_ascii=False, indent=2))
        return

    if args.compute_agreement:
        r1 = json.loads(open(args.compute_agreement[0], "r", encoding="utf-8").read())
        r2 = json.loads(open(args.compute_agreement[1], "r", encoding="utf-8").read())
        dk = json.loads(open(args.decode_key, "r", encoding="utf-8").read()) if args.decode_key else None
        rep = compute_agreement_report(r1, r2, dk)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
