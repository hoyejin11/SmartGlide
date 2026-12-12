# ── 공통 첫 셀 ──
!pip -q install scikit-learn==1.9.0 joblib==1.5.3 numpy==2.5.1
from google.colab import drive; drive.mount('/content/drive')
import sys; sys.path.append('/content/drive/MyDrive/smartglide/code')
#import features, physics, units
import sklearn, numpy; print("sklearn", sklearn.__version__, "| numpy", numpy.__version__)