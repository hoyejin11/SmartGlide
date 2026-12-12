# physics.py — r 4형제 + D_req. ★상수는 현장 실측·캘리브레이션 값으로 교체★
# 자체 테스트: python physics.py  (전부 통과해야 통합 진행)
import numpy as np
import units as U

G = 9.81
MU_DRY, MU_WET = 0.6, 0.3
MU = MU_DRY                  # 슬립 학습이 런타임에 하향/복원 (main.py)
LF = 0.20                    # ★H1 실측: 무게중심→앞바퀴축 수평거리[m] (짐 최전방 최악 기준)
H = 0.15                     # ★H1 실측: 무게중심 높이[m] (인형+짐 최상부 최악 기준)
W = 0.40                     # ★H1 실측: 뒷바퀴 좌우 간격[m]
A_MAX = 3.0                  # ★캘리브레이션: 기구 최대 감속[m/s²]
T_SYS = 0.25                 # ★실측: 시스템 반응시간[s]
R_FLOOR = 0.05               # r 하한 (0 나누기 방지)


def r_slope(pitch):
    """전복 한계. 낮고 긴 카트는 통상 1.0 근처(전복 여유 큼) — 정상이다."""
    a_lim = G * (LF / H * np.cos(pitch) - np.sin(abs(pitch)))
    return float(np.clip(a_lim / A_MAX, R_FLOOR, 1.0))


def r_curve(ay):
    """마찰원: 횡가속도가 쓴 만큼 제동용 마찰 잔액이 줄어든다. μ 등장."""
    x = min(abs(ay) / (MU * G), 0.999)
    return float(np.clip(np.sqrt(1.0 - x * x), R_FLOOR, 1.0))


def r_bump(az_min_02s):
    """수직 접지: aReal_z(위+)가 음수 = 순간 접지 감소. 호출부가 0.2s 최솟값 전달."""
    if az_min_02s >= 0:
        return 1.0
    return float(np.clip(1.0 + az_min_02s / G, R_FLOOR, 1.0))


def r_load(roll_bias):
    """편하중: 가벼운 쪽 바퀴 기준 제동 상한. roll_bias는 상시 성분(steady_roll)!"""
    return float(np.clip(1.0 - 2.0 * H * np.tan(abs(roll_bias)) / W, R_FLOOR, 1.0))


def r_total(pitch, ay, az_min, roll_bias):
    return min(r_slope(pitch), r_curve(ay), r_bump(az_min), r_load(roll_bias))


def d_req(v, r):
    """필요 제동거리 = 반응 공주거리 + 제동거리(v²)."""
    return v * T_SYS + v * v / (2.0 * A_MAX * r)


def steady_roll(buf):
    """편하중용 상시 roll: 최근 버퍼(N,15)에서 |a_y| 작은(직진·정지) 샘플의 roll 평균.
    커브 원심력 roll과 편하중 roll을 구분하는 핵심 — 순간 roll을 쓰면 과잉 제동."""
    buf = np.asarray(buf, dtype=float)
    if len(buf) == 0:
        return 0.0
    m = np.abs(buf[:, U.ARY]) < 0.5
    if m.sum() < 10:
        return 0.0
    return float(buf[m, U.ROLL].mean())


def load_split(roll_bias):
    """대시보드용: 좌측 바퀴 하중 비율 = ½ + H·tanφ/W"""
    return float(np.clip(0.5 + H * np.tan(roll_bias) / W, 0.0, 1.0))


def slip_now(v_wheel, ax, a_target):
    """슬립 순간 판정(1틱). main.py가 4틱(0.2s) 연속일 때 확정."""
    return (v_wheel < 0.1) and (abs(ax) < 0.5 * a_target) and (a_target > 0.5)


# ── 자체 단위 테스트 ──
if __name__ == "__main__":
    ok = True

    def check(name, cond, detail=""):
        global ok
        mark = "통과" if cond else "★실패★"
        print(f"  [{mark}] {name} {detail}")
        ok = ok and cond

    print("physics.py 단위 테스트")
    check("정지·평지 r_total = 1.0",
          abs(r_total(0, 0, 0, 0) - 1.0) < 1e-9)
    check("r_slope: 통상 각도에선 1.0 (낮고 긴 카트 — 정상)",
          r_slope(np.radians(20)) == 1.0)
    check("r_slope: 극단 경사에서 하락(단조성)",
          r_slope(np.radians(60)) < 1.0, f"→ {r_slope(np.radians(60)):.3f}")
    v = r_curve(0.9 * MU * G)
    check("r_curve(0.9μg) ≈ 0.436", abs(v - np.sqrt(1 - 0.81)) < 1e-6, f"→ {v:.3f}")
    check("r_curve 클램프: ay > μg 에서도 안전", r_curve(2 * MU * G) >= R_FLOOR)
    v = r_bump(-4.9)
    check("r_bump(-4.9) ≈ 0.50", abs(v - (1 - 4.9 / G)) < 1e-6, f"→ {v:.3f}")
    check("r_bump: 눌리는 방향(+)은 1.0", r_bump(3.0) == 1.0)
    v = r_load(np.radians(8))
    check("r_load(roll 8°) ≈ 0.895", abs(v - 0.8946) < 0.002, f"→ {v:.3f}")
    v = d_req(1.5, 1.0)
    check("D_req(v=1.5, r=1) = 0.75m", abs(v - 0.75) < 1e-9, f"→ {v:.3f}")
    check("D_req: r 하락 시 증가('세게 못 잡으니 일찍 잡는다')",
          d_req(1.5, 0.5) > d_req(1.5, 1.0))
    # steady_roll: 커브 구간(|ay| 큼)의 roll은 무시되는지
    buf = np.zeros((40, 15))
    buf[:20, U.ROLL] = np.radians(5); buf[:20, U.ARY] = 0.0   # 직진, 상시 5도
    buf[20:, U.ROLL] = np.radians(20); buf[20:, U.ARY] = 2.0  # 커브 순간 20도
    v = steady_roll(buf)
    check("steady_roll: 커브 roll 배제", abs(v - np.radians(5)) < 1e-9,
          f"→ {np.degrees(v):.1f}°")
    check("load_split(0) = 0.5", abs(load_split(0.0) - 0.5) < 1e-9)
    check("slip_now 정지 직전 오작동 방지(a_target 작으면 False)",
          not slip_now(0.05, 0.1, 0.4))

    print("\n=> " + ("전부 통과 — 통합 진행 가능"
                     if ok else "실패 항목 있음 — 수정 후 재실행"))
    raise SystemExit(0 if ok else 1)
