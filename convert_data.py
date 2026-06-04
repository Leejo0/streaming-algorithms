"""
convert_data.py
----------------
Online Retail.xlsx 파일을 스트리밍 처리에 적합한 CSV로 1회 변환한다.

openpyxl 의 read_only 모드를 사용하여 워크북 전체를 메모리에 올리지 않고
행(row) 단위로 읽어 CSV 로 흘려보낸다(streaming write).
"""

import csv
import sys
from openpyxl import load_workbook

SRC = "Online Retail.xlsx"
DST = "online_retail.csv"


def convert():
    wb = load_workbook(SRC, read_only=True, data_only=True)
    ws = wb.active

    n = 0
    with open(DST, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in ws.iter_rows(values_only=True):
            # 빈 행 스킵
            if row is None:
                continue
            writer.writerow(["" if v is None else v for v in row])
            n += 1
            if n % 50000 == 0:
                print(f"  ... {n} rows written")

    wb.close()
    print(f"[완료] 총 {n} 행을 {DST} 로 저장했습니다.")
    return n


if __name__ == "__main__":
    convert()
