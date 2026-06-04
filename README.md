# 스트리밍 알고리즘 비교 실험: Bloom Filter vs Count-Min Sketch

대용량 데이터 스트림 환경에서 전체 데이터를 저장하지 않고 근사 계산을 수행하는
스트리밍 알고리즘 2종(**Bloom Filter**, **Count-Min Sketch**)을 직접 구현하고,
**정확도 · 메모리 · 처리시간** 트레이드오프를 비교한다.

- 데이터셋: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (541,909 레코드)
- 스트림 키: `StockCode` (상품 구매 이벤트 스트림)

## 파일 구성

| 파일 | 설명 |
|---|---|
| `bloom_filter.py` | Bloom Filter 직접 구현 (비트 배열 + 이중 해싱) |
| `count_min_sketch.py` | Count-Min Sketch 직접 구현 (numpy 2D 카운터) |
| `convert_data.py` | `Online Retail.xlsx` → `online_retail.csv` 스트리밍 변환 (1회) |
| `experiment.py` | 실험 메인: 스트리밍, Ground Truth, 정확도/메모리/시간 측정, 파라미터 스윕, 그래프 |
| `requirements.txt` | 의존 패키지 |
| `Online Retail.xlsx` | 원본 데이터셋 |

## 실행 방법

```bash
pip install -r requirements.txt

# 1) xlsx -> csv (최초 1회)
python convert_data.py

# 2) 실험 실행 (Ground Truth, 파라미터 스윕, 그래프 생성)
python experiment.py
```

실행하면 `results/` 폴더에 그래프 PNG, `results_summary.md`, `results.json` 이 생성된다.

## 핵심 설계

- **진정한 스트리밍**: `experiment.py` 의 `stream_keys()` 는 CSV 를 `csv.reader` 로
  한 줄씩 읽어 키만 `yield` 한다. 전체 데이터를 리스트로 메모리에 적재하지 않는다.
- **Ground Truth**: 정확 비교를 위해 `set`(포함 여부)과 `Counter`(빈도)를 1회 패스로 계산.
- **Bloom Filter 정확도**: 존재하지 않는 합성 키 100,000개를 질의하여 **거짓 양성률(FPR)** 측정.
  실제 원소 전체를 질의하여 **거짓 음성(False Negative) = 0** 임을 검증.
- **Count-Min Sketch 정확도**: 모든 고유 키에 대해 추정 빈도 vs 실제 빈도의
  **상대오차 / 절대오차 / 과대추정 비율** 측정.
