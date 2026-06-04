"""
experiment.py
--------------
스트리밍 알고리즘 비교 실험 (Bloom Filter vs Count-Min Sketch)

데이터: Online Retail (online_retail.csv, 541,909 레코드)
스트림 키: StockCode (상품 구매 이벤트 스트림)

측정 항목:
  - 정확도 : Bloom -> False Positive Rate / Count-Min -> 상대오차
  - 메모리 : 자료구조 실제 크기(bytes)
  - 시간   : 전체 처리 시간, 초당 처리량(throughput)

실행:
  python experiment.py
산출물:
  results/ 폴더에 PNG 그래프 및 results_summary.md (표) 저장
"""

import csv
import os
import sys
import time
import json
import random
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bloom_filter import BloomFilter
from count_min_sketch import CountMinSketch

CSV_PATH = "online_retail.csv"
KEY_COL = 1          # StockCode
OUT_DIR = "results"

random.seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# 스트림 / Ground Truth
# ---------------------------------------------------------------------------
def stream_keys(path=CSV_PATH, key_col=KEY_COL):
    """CSV 를 한 줄씩 읽어 키(StockCode)를 yield 한다.
    전체 데이터를 메모리에 적재하지 않는 진정한 스트리밍 방식."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # 헤더 스킵
        for row in reader:
            if not row or len(row) <= key_col:
                continue
            key = row[key_col].strip()
            if key == "":
                continue
            yield key


def build_ground_truth():
    """정확한 결과(set + Counter)를 1회 스트림 패스로 계산한다."""
    true_set = set()
    true_counter = Counter()
    total = 0
    for key in stream_keys():
        true_set.add(key)
        true_counter[key] += 1
        total += 1
    return true_set, true_counter, total


def deep_size(obj):
    """set / dict(Counter) 의 대략적 실제 메모리(bytes) 추정.
    컨테이너 + 키 문자열 + (Counter의 경우)값 정수 크기 합산."""
    size = sys.getsizeof(obj)
    if isinstance(obj, (set, frozenset)):
        for e in obj:
            size += sys.getsizeof(e)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            size += sys.getsizeof(k) + sys.getsizeof(v)
    return size


# ---------------------------------------------------------------------------
# Bloom Filter 실험
# ---------------------------------------------------------------------------
def run_bloom(m_bits, k_hashes, true_set, neg_keys):
    """주어진 (m, k) 로 Bloom Filter 를 구축/평가한다."""
    bf = BloomFilter(m_bits, k_hashes)

    t0 = time.perf_counter()
    n = 0
    for key in stream_keys():
        bf.add(key)
        n += 1
    build_time = time.perf_counter() - t0

    # 거짓 음성 검사: 실제 원소는 모두 포함되어야 함
    false_neg = sum(1 for k in true_set if k not in bf)

    # 거짓 양성률: 존재하지 않는 키 질의 중 '포함'으로 잘못 판정된 비율
    fp = sum(1 for k in neg_keys if k in bf)
    fpr = fp / len(neg_keys)

    return {
        "m_bits": m_bits,
        "k_hashes": k_hashes,
        "n_inserted": n,
        "build_time_s": build_time,
        "throughput": n / build_time,
        "mem_bytes": bf.size_bytes(),
        "mem_kb": bf.size_bytes() / 1024,
        "false_negatives": false_neg,
        "false_positives": fp,
        "neg_queries": len(neg_keys),
        "empirical_fpr": fpr,
        "theoretical_fpr": bf.theoretical_fpr(n_distinct=len(true_set)),
        "n_distinct": len(true_set),
    }


# ---------------------------------------------------------------------------
# Count-Min Sketch 실험
# ---------------------------------------------------------------------------
def run_cms(width, depth, true_counter, total):
    """주어진 (width, depth) 로 Count-Min Sketch 를 구축/평가한다."""
    cms = CountMinSketch(width, depth)

    t0 = time.perf_counter()
    n = 0
    for key in stream_keys():
        cms.add(key)
        n += 1
    build_time = time.perf_counter() - t0

    # 모든 고유 키에 대해 추정값 vs 실제값 비교
    abs_errors = []
    rel_errors = []
    overest = 0
    for key, true_c in true_counter.items():
        est = cms.estimate(key)
        err = est - true_c          # CMS 특성상 항상 >= 0
        abs_errors.append(err)
        rel_errors.append(err / true_c)
        if est > true_c:
            overest += 1

    abs_errors = np.array(abs_errors, dtype=float)
    rel_errors = np.array(rel_errors, dtype=float)

    abs_bound, delta = cms.error_bound(total)

    return {
        "width": width,
        "depth": depth,
        "n_inserted": n,
        "build_time_s": build_time,
        "throughput": n / build_time,
        "mem_bytes": cms.size_bytes(),
        "mem_kb": cms.size_bytes() / 1024,
        "unique_keys": len(true_counter),
        "mean_abs_error": float(abs_errors.mean()),
        "max_abs_error": float(abs_errors.max()),
        "mean_rel_error": float(rel_errors.mean()),
        "max_rel_error": float(rel_errors.max()),
        "overestimate_ratio": overest / len(true_counter),
        "theoretical_abs_bound": abs_bound,
        "theoretical_delta": delta,
    }


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("STEP 1) Ground Truth 계산 (전체 1회 스트림 패스)")
    print("=" * 70)
    t0 = time.perf_counter()
    true_set, true_counter, total = build_ground_truth()
    gt_time = time.perf_counter() - t0
    n_unique = len(true_set)
    gt_set_mem = deep_size(true_set)
    gt_counter_mem = deep_size(true_counter)

    print(f"  총 레코드 수        : {total:,}")
    print(f"  고유 StockCode 수   : {n_unique:,}")
    print(f"  Ground Truth 시간   : {gt_time:.2f}s")
    print(f"  정확한 set 메모리   : {gt_set_mem/1024:.1f} KB")
    print(f"  정확한 Counter 메모리: {gt_counter_mem/1024:.1f} KB")

    # Bloom 거짓양성 평가용: 절대 존재하지 않는 합성 키 10만 개
    neg_keys = [f"__NOTEXIST__{i}" for i in range(100_000)]
    assert all(k not in true_set for k in neg_keys[:100])

    results = {
        "dataset": {
            "total_records": total,
            "unique_stockcodes": n_unique,
            "gt_set_mem_kb": gt_set_mem / 1024,
            "gt_counter_mem_kb": gt_counter_mem / 1024,
            "gt_time_s": gt_time,
        }
    }

    # -------------------------------------------------------------------
    # Bloom Filter 파라미터 스윕
    # -------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2) Bloom Filter 실험 (파라미터 스윕)")
    print("=" * 70)

    bloom_runs = []
    # (A) m(비트수) 변화 — k 고정
    print("\n[A] 비트 배열 크기 m 변화 (k=7 고정)")
    for m_bits in [8_000, 16_000, 32_000, 64_000, 128_000]:
        r = run_bloom(m_bits, 7, true_set, neg_keys)
        r["sweep"] = "m"
        bloom_runs.append(r)
        print(f"  m={m_bits:>7,} k=7 | mem={r['mem_kb']:6.2f}KB "
              f"| FPR(emp)={r['empirical_fpr']:.4%} FPR(theory)={r['theoretical_fpr']:.4%} "
              f"| FN={r['false_negatives']} | {r['throughput']:,.0f} keys/s")

    # (B) k(해시 개수) 변화 — m 고정
    print("\n[B] 해시 함수 개수 k 변화 (m=32,000 고정)")
    for k in [1, 2, 4, 7, 10, 14]:
        r = run_bloom(32_000, k, true_set, neg_keys)
        r["sweep"] = "k"
        bloom_runs.append(r)
        print(f"  m=32,000 k={k:>2} | mem={r['mem_kb']:6.2f}KB "
              f"| FPR(emp)={r['empirical_fpr']:.4%} FPR(theory)={r['theoretical_fpr']:.4%} "
              f"| FN={r['false_negatives']} | {r['throughput']:,.0f} keys/s")

    results["bloom"] = bloom_runs

    # -------------------------------------------------------------------
    # Count-Min Sketch 파라미터 스윕
    # -------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3) Count-Min Sketch 실험 (파라미터 스윕)")
    print("=" * 70)

    cms_runs = []
    # (A) width 변화 — depth 고정
    print("\n[A] width 변화 (depth=5 고정)")
    for w in [64, 128, 256, 512, 1024, 2048]:
        r = run_cms(w, 5, true_counter, total)
        r["sweep"] = "width"
        cms_runs.append(r)
        print(f"  w={w:>5} d=5 | mem={r['mem_kb']:7.2f}KB "
              f"| 평균상대오차={r['mean_rel_error']:.4f} 최대상대오차={r['max_rel_error']:.4f} "
              f"| {r['throughput']:,.0f} keys/s")

    # (B) depth 변화 — width 고정
    print("\n[B] depth 변화 (width=256 고정)")
    for d in [1, 2, 3, 5, 7, 10]:
        r = run_cms(256, d, true_counter, total)
        r["sweep"] = "depth"
        cms_runs.append(r)
        print(f"  w=256 d={d:>2} | mem={r['mem_kb']:7.2f}KB "
              f"| 평균상대오차={r['mean_rel_error']:.4f} 최대상대오차={r['max_rel_error']:.4f} "
              f"| {r['throughput']:,.0f} keys/s")

    results["cms"] = cms_runs

    # -------------------------------------------------------------------
    # 결과 저장 (JSON + Markdown 표) + 그래프
    # -------------------------------------------------------------------
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    write_markdown(results)
    make_plots(results)

    print("\n" + "=" * 70)
    print(f"[완료] 결과가 '{OUT_DIR}/' 폴더에 저장되었습니다.")
    print("  - results.json")
    print("  - results_summary.md")
    print("  - bloom_*.png / cms_*.png")
    print("=" * 70)


# ---------------------------------------------------------------------------
# 마크다운 표 작성
# ---------------------------------------------------------------------------
def write_markdown(results):
    lines = []
    ds = results["dataset"]
    lines.append("# 실험 결과 요약 (자동 생성)\n")
    lines.append(f"- 총 레코드 수: **{ds['total_records']:,}**")
    lines.append(f"- 고유 StockCode 수: **{ds['unique_stockcodes']:,}**")
    lines.append(f"- 정확한 set 메모리(Bloom Ground Truth): **{ds['gt_set_mem_kb']:.1f} KB**")
    lines.append(f"- 정확한 Counter 메모리(CMS Ground Truth): **{ds['gt_counter_mem_kb']:.1f} KB**\n")

    # Bloom - m sweep
    lines.append("## Bloom Filter — 비트 배열 크기(m) 변화 (k=7)\n")
    lines.append("| m (bits) | 메모리(KB) | 경험적 FPR | 이론적 FPR | False Neg | 처리량(keys/s) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in results["bloom"]:
        if r["sweep"] == "m":
            lines.append(f"| {r['m_bits']:,} | {r['mem_kb']:.2f} | {r['empirical_fpr']:.4%} | "
                         f"{r['theoretical_fpr']:.4%} | {r['false_negatives']} | {r['throughput']:,.0f} |")

    lines.append("\n## Bloom Filter — 해시 함수 개수(k) 변화 (m=32,000)\n")
    lines.append("| k | 메모리(KB) | 경험적 FPR | 이론적 FPR | False Neg | 처리량(keys/s) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in results["bloom"]:
        if r["sweep"] == "k":
            lines.append(f"| {r['k_hashes']} | {r['mem_kb']:.2f} | {r['empirical_fpr']:.4%} | "
                         f"{r['theoretical_fpr']:.4%} | {r['false_negatives']} | {r['throughput']:,.0f} |")

    # CMS - width sweep
    lines.append("\n## Count-Min Sketch — width 변화 (depth=5)\n")
    lines.append("| width | 메모리(KB) | 평균 상대오차 | 최대 상대오차 | 평균 절대오차 | 처리량(keys/s) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in results["cms"]:
        if r["sweep"] == "width":
            lines.append(f"| {r['width']} | {r['mem_kb']:.2f} | {r['mean_rel_error']:.4f} | "
                         f"{r['max_rel_error']:.4f} | {r['mean_abs_error']:.2f} | {r['throughput']:,.0f} |")

    lines.append("\n## Count-Min Sketch — depth 변화 (width=256)\n")
    lines.append("| depth | 메모리(KB) | 평균 상대오차 | 최대 상대오차 | 평균 절대오차 | 처리량(keys/s) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in results["cms"]:
        if r["sweep"] == "depth":
            lines.append(f"| {r['depth']} | {r['mem_kb']:.2f} | {r['mean_rel_error']:.4f} | "
                         f"{r['max_rel_error']:.4f} | {r['mean_abs_error']:.2f} | {r['throughput']:,.0f} |")

    with open(os.path.join(OUT_DIR, "results_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# 그래프 생성
# ---------------------------------------------------------------------------
def make_plots(results):
    bloom = results["bloom"]
    cms = results["cms"]

    # 1) Bloom: m vs FPR & memory
    m_runs = [r for r in bloom if r["sweep"] == "m"]
    ms = [r["mem_kb"] for r in m_runs]
    fpr_e = [r["empirical_fpr"] for r in m_runs]
    fpr_t = [r["theoretical_fpr"] for r in m_runs]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(ms, fpr_e, "o-", color="tab:red", label="Empirical FPR")
    ax1.plot(ms, fpr_t, "s--", color="tab:orange", label="Theoretical FPR")
    ax1.set_xlabel("Memory (KB)")
    ax1.set_ylabel("False Positive Rate")
    ax1.set_title("Bloom Filter: Memory vs FPR (k=7)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "bloom_memory_vs_fpr.png"), dpi=130)
    plt.close(fig)

    # 2) Bloom: k vs FPR
    k_runs = [r for r in bloom if r["sweep"] == "k"]
    ks = [r["k_hashes"] for r in k_runs]
    kfpr_e = [r["empirical_fpr"] for r in k_runs]
    kfpr_t = [r["theoretical_fpr"] for r in k_runs]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, kfpr_e, "o-", color="tab:red", label="Empirical FPR")
    ax.plot(ks, kfpr_t, "s--", color="tab:orange", label="Theoretical FPR")
    ax.set_xlabel("Number of hash functions (k)")
    ax.set_ylabel("False Positive Rate")
    ax.set_title("Bloom Filter: k vs FPR (m=32,000 bits)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "bloom_k_vs_fpr.png"), dpi=130)
    plt.close(fig)

    # 3) CMS: width vs relative error & memory
    w_runs = [r for r in cms if r["sweep"] == "width"]
    wmem = [r["mem_kb"] for r in w_runs]
    wre = [r["mean_rel_error"] for r in w_runs]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(wmem, wre, "o-", color="tab:blue", label="Mean relative error")
    ax.set_xlabel("Memory (KB)")
    ax.set_ylabel("Mean relative error")
    ax.set_title("Count-Min Sketch: Memory vs Error (depth=5)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "cms_memory_vs_error.png"), dpi=130)
    plt.close(fig)

    # 4) CMS: depth vs relative error
    d_runs = [r for r in cms if r["sweep"] == "depth"]
    ds_ = [r["depth"] for r in d_runs]
    dre = [r["mean_rel_error"] for r in d_runs]
    dmax = [r["max_rel_error"] for r in d_runs]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ds_, dre, "o-", color="tab:blue", label="Mean relative error")
    ax.plot(ds_, dmax, "s--", color="tab:cyan", label="Max relative error")
    ax.set_xlabel("Depth (number of rows / hashes)")
    ax.set_ylabel("Relative error")
    ax.set_title("Count-Min Sketch: Depth vs Error (width=256)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "cms_depth_vs_error.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
