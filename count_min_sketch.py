"""
count_min_sketch.py
--------------------
Count-Min Sketch 직접 구현 (numpy 2차원 카운터 배열 사용).

[핵심 아이디어]
- depth(d) x width(w) 크기의 2차원 카운터 테이블을 둔다.
- 각 행마다 서로 다른 해시 함수를 사용한다.
- 원소 삽입(증가): 각 행 j 에 대해 col = h_j(item) % w 위치의 카운터를 += c.
- 빈도 추정: 각 행에서 읽은 카운터들 중 "최솟값(min)"을 반환한다.
  -> 해시 충돌은 항상 카운트를 "과대" 추정하므로, 여러 행의 최솟값이
     실제 빈도에 가장 가까운 상한 근사값이 된다.
  -> 즉 추정값 >= 실제값 (절대 과소추정하지 않음).

[해시 함수]
- 행 인덱스를 seed 로 섞어 md5 다이제스트를 만들고 width 로 나눈 나머지를 열로 사용.
"""

import hashlib
import math
import numpy as np


class CountMinSketch:
    def __init__(self, width: int, depth: int):
        """
        :param width: 각 행의 버킷 개수 (w)
        :param depth: 행(해시 함수) 개수 (d)
        """
        self.w = int(width)
        self.d = int(depth)
        # 빈도 합이 크므로 int64 사용
        self.table = np.zeros((self.d, self.w), dtype=np.int64)
        # 각 행마다 고정 seed (바이트) 부여
        self._seeds = [hashlib.md5(str(j).encode()).digest()[:4] for j in range(self.d)]

    def _col(self, item, j):
        h = hashlib.md5(self._seeds[j] + str(item).encode("utf-8")).digest()
        return int.from_bytes(h[:8], "little") % self.w

    def add(self, item, count: int = 1):
        for j in range(self.d):
            self.table[j, self._col(item, j)] += count

    def estimate(self, item) -> int:
        vals = [self.table[j, self._col(item, j)] for j in range(self.d)]
        return int(min(vals))

    # --- 메모리/이론 분석 헬퍼 ---
    def size_bytes(self) -> int:
        """카운터 테이블이 실제로 차지하는 바이트 크기."""
        return int(self.table.nbytes)

    def error_bound(self, total_count: int):
        """이론적 오차 한계.
        - 추가 오차 epsilon = e / w  (상대적, 전체합 N 에 곱함)
        - 확률 delta = e^{-d}
        반환: (절대오차상한 = epsilon*N, delta)
        """
        epsilon = math.e / self.w
        delta = math.exp(-self.d)
        return epsilon * total_count, delta
