"""
ml_model.py
Machine learning pipeline: predict next-day return direction (up/down).

Target
------
  1 = next day's close return is positive
  0 = next day's close return is zero or negative

Features (all use only past information at each prediction date)
-----------------------------------------------------------------
  - Lagged daily returns (1, 2, 3, 5, 10 days)
  - Rolling mean return (5, 10, 20 days)
  - Rolling std of return (5, 10, 20 days)
  - SMA ratio: Close / SMA_20, Close / SMA_50
  - Momentum: 10-day, 20-day price change
  - Volume change (if volume available)
  - RSI (14-period)

Split
-----
  Chronological 80/20 train/test.  No random shuffling.

Model
-----
  Pure-NumPy Decision Tree (CART-style) ensemble.
  sklearn C-extension DLLs are blocked by the system Application Control
  policy, so this module is implemented entirely in Python/NumPy without
  importing any sklearn compiled extensions.

  The ensemble uses:
    - 50 decision tree stumps (max_depth=3) trained on bootstrap samples.
    - Majority vote aggregation.
    This is equivalent in concept to a shallow Random Forest.

  Baseline: always predict the majority class from the training set.
"""

import pandas as pd
import numpy as np

from .volatility import compute_rsi

# ── Pure-Python / NumPy Decision Stump ───────────────────────────────────────

class DecisionStump:
    """
    A single-split decision tree (depth-1) using the best Gini split.
    Supports multi-level depth via recursive construction.
    """
    def __init__(self, max_depth=3, min_samples_leaf=5):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        # Learned parameters
        self.feat_idx = None
        self.threshold = None
        self.left_pred = None
        self.right_pred = None
        self.left_tree = None
        self.right_tree = None
        self.is_leaf = False
        self.leaf_pred = None

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p = np.mean(y)
        return 2 * p * (1 - p)

    def _best_split(self, X, y):
        best_gain = -1
        best_feat = 0
        best_thresh = 0.0
        n, n_feat = X.shape
        parent_gini = self._gini(y)

        for f in range(n_feat):
            vals = X[:, f]
            # Use percentile-based thresholds to limit split candidates
            unique_vals = np.unique(vals)
            if len(unique_vals) < 2:
                continue
            # Sample up to 20 candidate thresholds
            if len(unique_vals) > 20:
                percentiles = np.percentile(vals, np.linspace(5, 95, 20))
                thresholds = np.unique(percentiles)
            else:
                thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2

            for t in thresholds:
                left_mask = vals <= t
                right_mask = ~left_mask
                nl, nr = left_mask.sum(), right_mask.sum()
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                g = (parent_gini
                     - (nl / n) * self._gini(y[left_mask])
                     - (nr / n) * self._gini(y[right_mask]))
                if g > best_gain:
                    best_gain = g
                    best_feat = f
                    best_thresh = t

        return best_feat, best_thresh, best_gain

    def fit(self, X, y, depth=0):
        # Pure leaf
        if len(y) == 0:
            self.is_leaf = True
            self.leaf_pred = 0
            return self

        if depth >= self.max_depth or len(np.unique(y)) == 1 or len(y) < 2 * self.min_samples_leaf:
            self.is_leaf = True
            self.leaf_pred = int(np.round(np.mean(y)))
            return self

        feat, thresh, gain = self._best_split(X, y)
        if gain <= 0:
            self.is_leaf = True
            self.leaf_pred = int(np.round(np.mean(y)))
            return self

        self.feat_idx = feat
        self.threshold = thresh

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask

        self.left_tree = DecisionStump(self.max_depth, self.min_samples_leaf)
        self.left_tree.fit(X[left_mask], y[left_mask], depth + 1)

        self.right_tree = DecisionStump(self.max_depth, self.min_samples_leaf)
        self.right_tree.fit(X[right_mask], y[right_mask], depth + 1)

        return self

    def predict_proba_one(self, x):
        """Return probability of class 1 for a single sample vector."""
        if self.is_leaf:
            return float(self.leaf_pred)
        if x[self.feat_idx] <= self.threshold:
            return self.left_tree.predict_proba_one(x)
        else:
            return self.right_tree.predict_proba_one(x)

    def predict_proba(self, X):
        return np.array([self.predict_proba_one(x) for x in X])

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class BaggedStumpEnsemble:
    """
    Bagged ensemble of DecisionStumps.
    Acts as a shallow Random Forest.
    """
    def __init__(self, n_estimators=30, max_depth=3, min_samples_leaf=10,
                 max_features=0.7, random_state=42):
        self.n_estimators     = n_estimators
        self.max_depth        = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features     = max_features
        self.random_state     = random_state
        self.trees_           = []
        self.feature_indices_ = []

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape
        n_sel = max(1, int(n_features * self.max_features))

        for i in range(self.n_estimators):
            idx = rng.choice(n_samples, size=n_samples, replace=True)
            feat_idx = np.sort(rng.choice(n_features, size=n_sel, replace=False))
            self.feature_indices_.append(feat_idx)

            tree = DecisionStump(self.max_depth, self.min_samples_leaf)
            tree.fit(X[idx][:, feat_idx], y[idx])
            self.trees_.append(tree)
        return self

    def predict_proba(self, X):
        all_proba = np.zeros(X.shape[0])
        for tree, feat_idx in zip(self.trees_, self.feature_indices_):
            all_proba += tree.predict_proba(X[:, feat_idx])
        return all_proba / self.n_estimators

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    @property
    def feature_importances_(self):
        """
        Approximate feature importance: fraction of splits using each feature,
        weighted by tree count.
        """
        n_full = max(fi.max() for fi in self.feature_indices_) + 1
        total = np.zeros(n_full)
        for tree, feat_idx in zip(self.trees_, self.feature_indices_):
            # Count splits at non-leaf nodes recursively
            self._count_splits(tree, feat_idx, total)
        s = total.sum()
        return total / s if s > 0 else total

    def _count_splits(self, node, feat_idx, counts):
        if node.is_leaf:
            return
        # Map local feature index back to global
        global_feat = feat_idx[node.feat_idx]
        counts[global_feat] += 1
        if node.left_tree:
            self._count_splits(node.left_tree, feat_idx, counts)
        if node.right_tree:
            self._count_splits(node.right_tree, feat_idx, counts)


# ── Metrics (pure NumPy) ──────────────────────────────────────────────────────

def accuracy(y_true, y_pred):
    return float(np.mean(np.array(y_true) == np.array(y_pred)))


def precision(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0


def recall(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0


def f1(y_true, y_pred):
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def confusion_matrix_np(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    return np.array([[tn, fp], [fn, tp]])


def standard_scale(X_train, X_test):
    """Z-score scaling fitted on train set only."""
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    return (X_train - mu) / sd, (X_test - mu) / sd


# ── Feature Engineering ───────────────────────────────────────────────────────

def build_features(stock_df):
    """
    Build the feature matrix for one stock.
    stock_df must have columns: Date, Close, Daily_Return, Volume (optional).
    Returns X (DataFrame), y (Series), dates (Series), feature_cols (list).
    """
    df = stock_df.sort_values("Date").copy().reset_index(drop=True)
    close = df["Close"]
    ret   = df["Daily_Return"]

    # Lagged returns
    for lag in [1, 2, 3, 5, 10]:
        df[f"lag_ret_{lag}"] = ret.shift(lag)

    # Rolling mean and std of returns
    for w in [5, 10, 20]:
        df[f"roll_mean_{w}"] = ret.shift(1).rolling(w).mean()
        df[f"roll_std_{w}"]  = ret.shift(1).rolling(w).std()

    # SMA ratios: price relative to its own moving average
    for w in [20, 50]:
        sma = close.rolling(w).mean().shift(1)
        df[f"sma_ratio_{w}"] = close / sma.replace(0, np.nan)

    # Price momentum
    for w in [10, 20]:
        df[f"momentum_{w}"] = close.pct_change(w).shift(1)

    # RSI
    df["rsi_14"] = compute_rsi(close, period=14).shift(1)

    # Volume change (if volume column exists and has real data)
    if "Volume" in df.columns and df["Volume"].notna().sum() > 100:
        df["vol_change"] = df["Volume"].pct_change(1).shift(1)

    # Target: next day return direction (1 = up, 0 = flat/down)
    df["target"] = (ret.shift(-1) > 0).astype(int)

    feature_cols = [c for c in df.columns
                    if c.startswith(("lag_", "roll_", "sma_", "momentum_", "rsi_", "vol_"))]

    df = df.dropna(subset=feature_cols + ["target"])

    X     = df[feature_cols]
    y     = df["target"]
    dates = df["Date"]

    return X, y, dates, feature_cols


# ── Training and Evaluation ───────────────────────────────────────────────────

def train_evaluate(X, y, dates):
    """
    Chronological 80/20 train/test split.
    Trains a BaggedStumpEnsemble and evaluates it.
    Returns model, metrics, confusion matrix, feature importances, test_df.
    """
    n = len(X)
    if n < 100:
        return None, {"error": "insufficient data"}, None, None, None

    split = int(n * 0.80)

    X_train = X.iloc[:split].values.astype(float)
    X_test  = X.iloc[split:].values.astype(float)
    y_train = y.iloc[:split].values.astype(int)
    y_test  = y.iloc[split:].values.astype(int)
    dates_test = dates.iloc[split:]

    # Handle any remaining NaNs by imputing with column means from train set
    col_means = np.nanmean(X_train, axis=0)
    for col_i in range(X_train.shape[1]):
        nan_mask_tr = np.isnan(X_train[:, col_i])
        nan_mask_te = np.isnan(X_test[:, col_i])
        X_train[nan_mask_tr, col_i] = col_means[col_i]
        X_test[nan_mask_te, col_i]  = col_means[col_i]

    # Scale (fit on train only)
    X_train_sc, X_test_sc = standard_scale(X_train, X_test)

    # Train ensemble
    model = BaggedStumpEnsemble(
        n_estimators=20,
        max_depth=3,
        min_samples_leaf=15,
        max_features=0.6,
        random_state=42,
    )
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)

    # Baseline: always predict training majority class
    majority_class = int(np.round(np.mean(y_train)))
    y_baseline = np.full(len(y_test), majority_class)

    metrics = {
        "Model_Accuracy":     round(accuracy(y_test, y_pred)  * 100, 2),
        "Model_Precision":    round(precision(y_test, y_pred) * 100, 2),
        "Model_Recall":       round(recall(y_test, y_pred)    * 100, 2),
        "Model_F1":           round(f1(y_test, y_pred)        * 100, 2),
        "Baseline_Accuracy":  round(accuracy(y_test, y_baseline) * 100, 2),
        "Train_Size":         split,
        "Test_Size":          len(y_test),
        "Positive_Class_Pct": round(float(np.mean(y_test)) * 100, 1),
    }

    conf_mat = confusion_matrix_np(y_test, y_pred)

    n_full = len(X.columns)
    raw_imp = model.feature_importances_
    # Pad or trim to match feature count
    imp_aligned = np.zeros(n_full)
    for i in range(min(n_full, len(raw_imp))):
        imp_aligned[i] = raw_imp[i]

    feature_importance = pd.DataFrame({
        "Feature":    X.columns.tolist(),
        "Importance": imp_aligned,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    test_df = pd.DataFrame({
        "Date":      dates_test.values,
        "Actual":    y_test,
        "Predicted": y_pred,
    })

    return model, metrics, conf_mat, feature_importance, test_df


# ── Pipeline Entry Point ──────────────────────────────────────────────────────

def run_ml_pipeline(combined_df, selected_tickers, metadata_df=None):
    """
    Run the ML pipeline on the stock with the most available data among
    the selected tickers.  Falls back to any stock if selection is empty.
    """
    counts = (
        combined_df[combined_df["Ticker"].isin(selected_tickers)]
        .groupby("Ticker")
        .size()
        .sort_values(ascending=False)
    )
    if counts.empty:
        counts = combined_df.groupby("Ticker").size().sort_values(ascending=False)

    target_ticker = counts.index[0]
    stock_df = combined_df[combined_df["Ticker"] == target_ticker].copy()

    print(f"  ML model training on: {target_ticker} ({len(stock_df)} rows)")

    X, y, dates, feature_cols = build_features(stock_df)
    model, metrics, conf_mat, feat_imp, test_df = train_evaluate(X, y, dates)

    return {
        "ticker":           target_ticker,
        "model":            model,
        "metrics":          metrics,
        "confusion_matrix": conf_mat,
        "feature_importance": feat_imp,
        "test_results":     test_df,
        "feature_cols":     feature_cols,
    }
