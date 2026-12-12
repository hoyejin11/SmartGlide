# brake_map.py — 목표 감속도[m/s²] → 서보 각도[deg] 보간표.
# ★CAL은 현장 캘리브레이션(가이드 14장 7번)에서 실측값으로 교체★
#   방법: 일정 속도 v0로 밀다 놓는 순간 각도 A 제동 → 정지거리 d 실측 → a = v0²/(2d)
#   각도 30/50/70(/90)에서 각 3회 평균. SW-B 기입, SW-A 검수.
import numpy as np

CAL = [
    (0.5, 30),   # (감속도 m/s², 서보각 deg) — 자리표시 값!
    (1.5, 50),
    (2.8, 70),
]

_A = [c[0] for c in CAL]
_ANG = [c[1] for c in CAL]


def angle_for(a_target):
    """요청 감속도 → 서보각 (표 범위 밖은 선형 외삽 없이 끝값, 0~90 클립)"""
    return int(np.clip(np.interp(a_target, _A, _ANG), 0, 90))


if __name__ == "__main__":
    for a in (0.3, 0.5, 1.0, 1.5, 2.0, 2.8, 3.5):
        print(f"a={a:4.1f} m/s² → 서보 {angle_for(a):2d}도")
