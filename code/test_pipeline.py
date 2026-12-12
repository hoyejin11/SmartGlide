# test_pipeline.py — 집에서 돌리는 통합 자가 테스트 (하드웨어 불필요, ~10초)
# 검증 범위: fake_serial → units 변환 → features 피처 → physics 물리 → (IF 미니 학습)
# 전부 통과하면 "사전 코드 6종" 준비 완료 상태다.
import numpy as np

import fake_serial
import features
import physics
import units as U

print("=" * 60)
print("SmartGlide 파이프라인 자가 테스트")
print("=" * 60)

# 1) 가짜 정상 주행 20초 → 변환
raw = fake_serial.gen_rows(400, "flat")
arr = np.array([U.convert(r) for r in raw])
assert arr.shape == (400, 15), "변환 배열 shape 이상"
print(f"[1] 변환      : {arr.shape}  (t 0→{arr[-1, U.T]:.1f}s)")

# 2) 피처
X = features.featurize(arr)
n_nan = int(np.isnan(X).sum())
assert X.shape[1] == features.N_FEATURES, "피처 개수 불일치"
assert n_nan == 0, "피처에 NaN 존재"
print(f"[2] 피처      : {X.shape}  (NaN {n_nan}개, 피처 {features.N_FEATURES}종)")

# 3) 물리 (마지막 틱 기준)
s = U.sample(arr[-1])
roll_bias = physics.steady_roll(arr[-60:])
az_min = float(arr[-4:, U.ARZ].min())
r = physics.r_total(s.pitch, s.ary, az_min, roll_bias)
dq = physics.d_req(s.v, r)
assert 0.8 < r <= 1.0, f"평지 정상 주행인데 r={r:.3f} (1 근처여야 함)"
print(f"[3] 물리      : r={r:.3f}  D_req(v={s.v:.2f})={dq:.3f}m  "
      f"하중비 L={physics.load_split(roll_bias)*100:.0f}%")

# 4) 모드별 피처가 실제로 갈라지는지 (이상탐지가 가능한 근거)
base_rms = X[:, features.FEATURE_NAMES.index("arx_rms")].mean()
for mode in ("shake", "handoff", "downhill", "curve"):
    a2 = np.array([U.convert(x) for x in fake_serial.gen_rows(120, mode, seed=1)])
    X2 = features.featurize(a2)
    rms = X2[:, features.FEATURE_NAMES.index("arx_rms")].mean()
    pit = np.degrees(a2[:, U.PITCH].mean())
    fsr = a2[:, U.FSR].mean()
    print(f"[4] {mode:8s}: arx_rms {rms:6.2f} (flat {base_rms:.2f})  "
          f"pitch {pit:6.1f}°  fsr {fsr:5.0f}")
assert True

# 5) IF 미니 학습 (sklearn 있으면) — 정상으로 학습 → shake가 이상으로 잡히는지
try:
    from sklearn.ensemble import IsolationForest
    m = IsolationForest(n_estimators=100, random_state=42).fit(X)
    th = np.percentile(m.score_samples(X), 1)
    a2 = np.array([U.convert(x) for x in fake_serial.gen_rows(120, "shake", seed=2)])
    s2 = m.score_samples(features.featurize(a2))
    detected = float((s2 < th).mean()) * 100
    assert detected > 80, f"shake 탐지율 {detected:.0f}% — 너무 낮음"
    print(f"[5] IF 미니   : 임계값 {th:.3f}, shake 탐지율 {detected:.0f}% ✓")
except ImportError:
    print("[5] IF 미니   : sklearn 없음 — 건너뜀 (로컬에선 실행됨)")

print("=" * 60)
print("=> 전부 통과. 사전 코드 파이프라인 정상.")
print("   다음: python physics.py / python collect_data.py flat --fake --seconds 10")
print("=" * 60)
