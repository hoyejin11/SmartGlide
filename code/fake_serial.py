# fake_serial.py — 가짜 아두이노. 하드웨어 없이 파이프라인 전체를 개발·테스트한다.
# 용법 1) 코드에서:  from fake_serial import FakeReader  → serial_reader.Reader 대신 주입
# 용법 2) CSV 생성:  python fake_serial.py flat 600 data/fake_flat.csv   (600샘플=30초)
#         모드: flat / downhill / shake / handoff / curve
import sys
import time
import numpy as np

_MODES = ("flat", "downhill", "shake", "handoff", "curve")


def _make_line(rng, t_ms, mode):
    """원시 15필드 한 줄 생성 (아두이노가 보내는 것과 같은 단위: LSB, deg, mm)"""
    pitch = rng.normal(0.0, 0.4)
    roll = rng.normal(0.0, 0.4)
    gyro = rng.normal(0, 30, 3)              # LSB
    ar = rng.normal(0, 250, 3)               # aReal LSB (정지·평지 노이즈 ≈ ±0.15 m/s²)
    fsr = 520 + rng.normal(0, 15)            # 쥔 상태
    v = max(0.0, 1.2 + rng.normal(0, 0.08))  # 보행 속도

    if mode == "downhill":
        pitch = -8.0 + rng.normal(0, 0.6)    # 내리막 8도
        v = max(0.0, 1.6 + rng.normal(0, 0.10))
    elif mode == "shake":                    # 과격하게 흔들기(이상 검증용)
        ar = rng.normal(0, 4000, 3)
        gyro = rng.normal(0, 3000, 3)
    elif mode == "handoff":                  # 손 놓침
        fsr = max(0.0, rng.normal(30, 10))
    elif mode == "curve":                    # 커브: 횡가속 + z축 각속도
        ar[1] += 2500                        # a_y ≈ +1.5 m/s²
        gyro[2] += 800

    seat = np.array([0.0, 0.0, 16384.0]) + rng.normal(0, 400, 3)  # 시트: 중력 포함 원시
    vals = [t_ms, round(pitch, 1), round(roll, 1),
            int(gyro[0]), int(gyro[1]), int(gyro[2]),
            int(ar[0]), int(ar[1]), int(ar[2]),
            int(seat[0]), int(seat[1]), int(seat[2]),
            int(fsr), 8190, round(v, 2)]
    return [float(x) for x in vals]


def gen_rows(n, mode="flat", seed=0, hz=20):
    """오프라인 일괄 생성: n개 원시 행 리스트 (sleep 없음 — 테스트·CSV용)"""
    assert mode in _MODES, f"mode는 {_MODES} 중 하나"
    rng = np.random.default_rng(seed)
    return [_make_line(rng, int(i * 1000 / hz), mode) for i in range(n)]


class FakeReader:
    """serial_reader.Reader와 동일 인터페이스(get_new/send). 실시간 20Hz 흉내."""

    def __init__(self, mode="flat", hz=20, seed=0):
        assert mode in _MODES
        self.mode, self.dt = mode, 1.0 / hz
        self.rng = np.random.default_rng(seed)
        self.t0 = time.time()
        self.last = self.t0

    def get_new(self):
        now = time.time()
        rows = []
        while self.last + self.dt <= now:
            self.last += self.dt
            rows.append(_make_line(self.rng, int((self.last - self.t0) * 1000), self.mode))
        return rows

    def send(self, msg):
        print(f"[FAKE 서보] {msg}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "flat"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    path = sys.argv[3] if len(sys.argv) > 3 else f"fake_{mode}.csv"
    rows = gen_rows(n, mode)
    with open(path, "w", encoding="utf-8") as f:
        f.write("t,pitch,roll,gx,gy,gz,arx,ary,arz,sax,say,saz,fsr,dist,v\n")
        for r in rows:
            f.write(",".join(f"{x:g}" for x in r) + "\n")
    print(f"[fake_serial] {mode} {n}샘플 → {path}")
