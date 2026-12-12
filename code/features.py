# features.py — 윈도우 통계 피처. ★학습과 실시간 추론이 반드시 이 파일의 같은 함수를 쓴다★
# 콜랩에서도 셀에 복사하지 말고 sys.path.append 후 import features 로만 사용할 것.
import numpy as np
import units as U

WIN = 20      # 윈도우 길이: 1.0초 @20Hz
STRIDE = 5    # 판정 주기: 0.25초

FEATURE_NAMES = (
    [f"{ax}_{st}" for ax in ("arx", "ary", "arz")
     for st in ("std", "rms", "ptp", "absmax")]          # 12: 프레임 aReal 3축
    + ["pitch_mean", "pitch_std", "roll_mean"]            # 3 (roll_mean=편하중 신호)
    + ["gx_rms", "gy_rms", "gz_rms"]                      # 3
    + ["seat_rms", "seat_ptp"]                            # 2: 시트 진동
    + ["seat_frame_ratio", "seat_frame_diff"]             # 2: IMU 비교(이상 증폭)
    + ["v_mean", "v_std"]                                 # 2
)
N_FEATURES = len(FEATURE_NAMES)  # 24


def _rms(x):
    return float(np.sqrt(np.mean(x * x)))


def window_features(win):
    """win: 변환 완료(물리 단위) 배열 (WIN, 15) → 피처 벡터 (24,)"""
    win = np.asarray(win, dtype=float)
    f = []
    for ch in (U.ARX, U.ARY, U.ARZ):
        x = win[:, ch]
        f += [float(x.std()), _rms(x), float(np.ptp(x)), float(np.abs(x).max())]
    f += [float(win[:, U.PITCH].mean()), float(win[:, U.PITCH].std()),
          float(win[:, U.ROLL].mean())]
    for ch in (U.GX, U.GY, U.GZ):
        f.append(_rms(win[:, ch]))
    seat = np.linalg.norm(win[:, [U.SAX, U.SAY, U.SAZ]], axis=1)
    frame = np.linalg.norm(win[:, [U.ARX, U.ARY, U.ARZ]], axis=1)
    sr, fr = _rms(seat), _rms(frame)
    f += [sr, float(np.ptp(seat)), sr / (fr + 1e-6), sr - fr]
    f += [float(win[:, U.V].mean()), float(win[:, U.V].std())]
    return np.array(f)


def sliding_windows(arr, win=WIN, stride=STRIDE):
    """변환 배열 (N,15) → 윈도우 제너레이터. 학습(train)과 EDA에서 사용."""
    arr = np.asarray(arr, dtype=float)
    for i in range(0, len(arr) - win + 1, stride):
        yield arr[i:i + win]


def featurize(arr, win=WIN, stride=STRIDE):
    """변환 배열 (N,15) → 피처 행렬 (n_windows, 24). 한 줄 편의 함수."""
    return np.array([window_features(w) for w in sliding_windows(arr, win, stride)])
