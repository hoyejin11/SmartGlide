# units.py — 단위 변환의 "단일 정의처". 변환 상수를 다른 파일에 절대 복사하지 말 것.
# 프로토콜(아두이노→PC, 20Hz): t,pitch,roll,gx,gy,gz,arx,ary,arz,sax,say,saz,fsr,dist,v
import numpy as np
from collections import namedtuple

# ── 컬럼 인덱스 (원시/변환 배열 공통) ──
T, PITCH, ROLL, GX, GY, GZ, ARX, ARY, ARZ, SAX, SAY, SAZ, FSR, DIST, V = range(15)
N_FIELDS = 15
NAMES = ["t", "pitch", "roll", "gx", "gy", "gz", "arx", "ary", "arz",
         "sax", "say", "saz", "fsr", "dist", "v"]

# ── 변환 상수 ──
DEG2RAD = np.pi / 180.0
ACC_SCALE = 9.81 / 16384.0   # MPU-6050 ±2g: LSB → m/s²
GYR_SCALE = 1.0 / 16.4       # MPU-6050 ±2000dps(DMP 기본): LSB → deg/s
DIST_INF_M = 8.0             # ToF 8m 이상 = 장애물 없음(∞ 취급)

# main.py에서 s.pitch 처럼 쓰기 위한 구조체 (dist_m 주의: 변환 후 이름)
Sample = namedtuple("Sample",
    "t pitch roll gx gy gz arx ary arz sax say saz fsr dist_m v")


def convert(raw):
    """원시 15필드(리스트/배열, 아두이노 단위) → 물리 단위 numpy 배열(15,).
    t[s], pitch/roll[rad], 자이로[deg/s], 가속도[m/s²], fsr[0~1023], dist[m], v[m/s]"""
    r = np.asarray(raw, dtype=float)
    out = np.empty(N_FIELDS)
    out[T]            = r[T] / 1000.0
    out[PITCH]        = r[PITCH] * DEG2RAD
    out[ROLL]         = r[ROLL] * DEG2RAD
    out[GX:GZ + 1]    = r[GX:GZ + 1] * GYR_SCALE
    out[ARX:ARZ + 1]  = r[ARX:ARZ + 1] * ACC_SCALE
    out[SAX:SAZ + 1]  = r[SAX:SAZ + 1] * ACC_SCALE
    out[FSR]          = r[FSR]
    d = r[DIST] / 1000.0
    out[DIST]         = np.inf if d >= DIST_INF_M else d
    out[V]            = r[V]
    return out


def sample(arr):
    """변환 배열(15,) → 이름으로 접근 가능한 Sample (예: s.pitch, s.dist_m)"""
    return Sample(*arr)
