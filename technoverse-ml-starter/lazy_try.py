"""CC2 (optional): rank ~30 models in one go. Needs:  pip install lazypredict
Use it to PICK CANDIDATES, then tune the best 1-2 with tune.py. Can take a few minutes."""
import config
from common import IS_CLF, load_split

try:
    from lazypredict.Supervised import LazyClassifier, LazyRegressor
except ImportError:
    raise SystemExit("Install it first:  pip install lazypredict")

X_train, y_train = load_split("train")
X_val, y_val = load_split("val")
lazy = LazyClassifier(verbose=0, ignore_warnings=True) if IS_CLF else LazyRegressor(verbose=0, ignore_warnings=True)
models, _ = lazy.fit(X_train, X_val, y_train, y_val)
print(models.head(15))
models.to_csv("results/lazy_results.csv")
print("\nSaved to results/lazy_results.csv")
