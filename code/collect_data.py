# collect_data.py — 데이터 수집기. ★파일명이 곧 RF 라벨★ (라벨은 가이드 11장 표기 준수)
# 용법:
#   python collect_data.py flat --port COM5          # 실기 수집, Ctrl+C로 종료
#   python collect_data.py flat --fake --seconds 30  # 집에서 가짜 데이터로 리허설
# 종료 시 리포트: 수신률(85% 미만이면 재수집!) + 채널별 min/max/std(죽은 채널 진단)
import argparse
import csv
import datetime
import os
import time

import numpy as np

import units as U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label", help="세션 라벨 = RF 클래스명 (flat/curve/bump/rough/"
                                  "downhill/dragged/load_bias/wet 또는 이상세션명)")
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--fake", action="store_true", help="FakeReader로 리허설")
    ap.add_argument("--mode", default="flat", help="--fake일 때 시뮬 모드")
    ap.add_argument("--seconds", type=float, default=0, help="자동 종료(0=Ctrl+C까지)")
    a = ap.parse_args()

    if a.fake:
        from fake_serial import FakeReader
        reader = FakeReader(mode=a.mode)
    else:
        from serial_reader import Reader
        reader = Reader(a.port)

    os.makedirs("data", exist_ok=True)
    fname = f"data/{a.label}_{datetime.datetime.now():%H%M%S}.csv"
    rows = []
    t0 = time.time()
    print(f"[수집 시작] {fname}  (종료: Ctrl+C{f' 또는 {a.seconds:.0f}s' if a.seconds else ''})")
    try:
        while True:
            for r in reader.get_new():
                rows.append(r)
                if len(rows) % 200 == 0:
                    el = time.time() - t0
                    print(f"  {len(rows):5d}샘플  {el:5.1f}s  실효 {len(rows)/el:4.1f}Hz")
            if a.seconds and time.time() - t0 >= a.seconds:
                break
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    dur = max(time.time() - t0, 1e-9)

    with open(fname, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(U.NAMES)
        w.writerows(rows)

    # ── 종료 리포트 ──
    n = len(rows)
    hz = n / dur
    drop = max(0.0, 1.0 - hz / 20.0) * 100
    print(f"\n[리포트] {fname}")
    print(f"  샘플 {n}개 / {dur:.1f}s → 실효 {hz:.1f}Hz (드랍 {drop:.0f}%)")
    if n == 0:
        print("  ★수신 0 — 포트/케이블/보레이트 확인★")
        return
    if drop > 15:
        print("  ★수신률 85% 미만 — 배선·포트 점검 후 이 세션 재수집 권장★")
    arr = np.array([U.convert(r) for r in rows])
    print(f"  {'채널':>6} {'min':>9} {'max':>9} {'std':>9}")
    for i in (U.PITCH, U.ROLL, U.ARX, U.ARY, U.ARZ, U.SAZ, U.FSR, U.DIST, U.V):
        col = arr[:, i]
        col = col[np.isfinite(col)]
        if len(col) == 0:
            print(f"  {U.NAMES[i]:>6} {'(전부 ∞ — ToF 범위 밖)':>30}")
            continue
        dead = "  ★분산 0 — 죽은 채널?★" if col.std() < 1e-9 else ""
        print(f"  {U.NAMES[i]:>6} {col.min():9.3f} {col.max():9.3f} {col.std():9.3f}{dead}")
    print("  (판정은 SW-A: 물리 타당성 — 경사 pitch 부호, 정지 aReal≈0, 끌려감 v 증가)")


if __name__ == "__main__":
    main()
