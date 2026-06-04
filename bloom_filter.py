"""
bloom_filter.py
----------------
Bloom Filter 직접 구현 (외부 라이브러리 없이 표준 라이브러리만 사용).

[핵심 아이디어]
- m 비트 크기의 비트 배열과 k 개의 해시 함수를 사용한다.
- 원소 삽입 시 k 개 해시값 위치의 비트를 1 로 설정한다.
- 조회 시 k 개 위치가 "모두" 1 이면 '포함(아마도)'으로 판정한다.
  -> 거짓 양성(False Positive) 은 발생할 수 있으나, 거짓 음성(False Negative) 은 절대 없다.

[해시 함수]
- 한 번의 md5 다이제스트에서 두 개의 32비트 해시(h1, h2)를 추출하고,
  Kirsch-Mitzenmacher 의 이중 해싱(double hashing) 기법으로
      g_i(x) = (h1 + i * h2) mod m   (i = 0 .. k-1)
  형태의 k 개 해시를 생성한다. (k 번 해시 계산 대신 1번으로 근사)
"""

import hashlib
import math


class BloomFilter:
    def __init__(self, m_bits: int, k_hashes: int):
        """
        :param m_bits:  비트 배열 크기 (m)
        :param k_hashes: 해시 함수 개수 (k)
        """
        self.m = int(m_bits)
        self.k = int(k_hashes)
        # 비트 배열: bytearray 1바이트 = 8비트 사용
        self.bits = bytearray((self.m + 7) // 8)
        self.n_inserted = 0

    # --- 내부: 한 원소에서 두 개의 기본 해시 추출 ---
    def _hashes(self, item):
        data = str(item).encode("utf-8")
        d = hashlib.md5(data).digest()  # 16 bytes
        h1 = int.from_bytes(d[0:8], "little")
        h2 = int.from_bytes(d[8:16], "little")
        # h2 가 0 이면 이중 해싱이 퇴화하므로 보정
        if h2 == 0:
            h2 = 1
        return h1, h2

    def _set_bit(self, idx):
        self.bits[idx >> 3] |= (1 << (idx & 7))

    def _get_bit(self, idx):
        return (self.bits[idx >> 3] >> (idx & 7)) & 1

    def add(self, item):
        h1, h2 = self._hashes(item)
        for i in range(self.k):
            idx = (h1 + i * h2) % self.m
            self._set_bit(idx)
        self.n_inserted += 1

    def __contains__(self, item):
        h1, h2 = self._hashes(item)
        for i in range(self.k):
            idx = (h1 + i * h2) % self.m
            if not self._get_bit(idx):
                return False  # 하나라도 0이면 확실히 미포함
        return True  # 전부 1이면 '아마도 포함'

    # --- 메모리/이론 분석 헬퍼 ---
    def size_bytes(self) -> int:
        """비트 배열이 실제로 차지하는 바이트 크기."""
        return len(self.bits)

    def theoretical_fpr(self, n_distinct=None) -> float:
        """이론적 거짓 양성률: (1 - e^{-k n / m})^k

        Bloom Filter 의 비트 패턴은 '서로 다른(distinct)' 원소 수에만 의존한다.
        (같은 원소를 여러 번 add 해도 같은 비트가 다시 1 이 될 뿐이다.)
        따라서 n 은 중복을 제외한 고유 원소 수를 사용해야 한다.
        n_distinct 가 주어지지 않으면 add 호출 횟수(중복 포함)를 사용한다.
        """
        if self.m == 0:
            return 1.0
        n = self.n_inserted if n_distinct is None else n_distinct
        return (1 - math.exp(-self.k * n / self.m)) ** self.k

    @staticmethod
    def optimal_params(n_expected: int, target_fpr: float):
        """목표 FPR 과 예상 원소 수로 최적 (m, k) 계산."""
        m = math.ceil(-(n_expected * math.log(target_fpr)) / (math.log(2) ** 2))
        k = max(1, round((m / n_expected) * math.log(2)))
        return m, k
