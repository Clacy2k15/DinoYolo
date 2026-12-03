# 以 NumPy 計算凍結的分類器和分數轉換，沿用匯出時的模型參數。
"""Evaluate frozen scikit-learn model parameters with NumPy only."""

import json

import numpy as np


SOURCE_NAMES = ("fusion", "roi_v2", "visual", "B1_verifier", "E2_verifier")


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


# 先減去最大值，再計算指數，可降低大分數造成的數值溢位。
def softmax(x):
    exp = np.exp(x - x.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class NumericHead:
    def __init__(self, spec, arrays):
        self.spec = spec
        self.arrays = arrays
        self.classes_ = self.array("classes")

    def array(self, key):
        return self.arrays[f"{self.spec['prefix']}_{key}"]

    # 依匯出模型種類重建前處理與分數，維持各類別原有的排列。
    def decision_function(self, features):
        x = np.asarray(features)
        if self.spec["transform"]:
            chunks = []
            for i, columns in enumerate(self.spec["transform"]):
                chunk = x[:, columns].copy()
                mean = self.array(f"mean{i}")
                scale = self.array(f"scale{i}")
                if self.spec.get("scale_in_input_dtype", False):
                    mean = mean.astype(chunk.dtype, copy=False)
                    scale = scale.astype(chunk.dtype, copy=False)
                chunk -= mean
                chunk /= scale
                chunks.append(chunk)
            x = np.concatenate(chunks, axis=1)
        if self.spec["kind"] == "linear":
            raw = x @ self.array("coef").T + self.array("intercept")
        else:
            base = self.array("baseline").reshape(-1)
            raw = np.broadcast_to(base, (len(x), len(base))).copy()
            for i in range(self.spec["iterations"]):
                for j in range(len(base)):
                    nodes = self.array(f"tree{i}_{j}")
                    index = np.zeros(len(x), dtype=np.intp)
                    for _ in range(len(nodes)):
                        active = np.flatnonzero(~nodes["is_leaf"][index].astype(bool))
                        if not active.size:
                            break
                        node = nodes[index[active]]
                        value = x[active, node["feature_idx"]]
                        left = np.where(np.isnan(value), node["missing_go_to_left"], value <= node["num_threshold"])
                        index[active] = np.where(left, node["left"], node["right"])
                    raw[:, j] += nodes["value"][index]
        return raw[:, 0] if raw.shape[1] == 1 else raw

    def predict_proba(self, features):
        score = self.decision_function(features)
        if score.ndim == 1:
            positive = sigmoid(score)
            return np.column_stack((1 - positive, positive))
        if self.spec.get("ovr"):
            probabilities = sigmoid(score)
            return probabilities / probabilities.sum(axis=1, keepdims=True)
        return softmax(score)

    def predict(self, features):
        score = self.decision_function(features)
        return self.classes_[(score > 0).astype(int) if score.ndim == 1 else score.argmax(axis=1)]


# 同時讀取 JSON 結構及 NPZ 陣列，將參數交給各數值分類頭。
def load_heads(directory):
    metadata = json.loads((directory / "heads.json").read_text(encoding="utf-8"))
    if metadata["version"] != 1:
        raise ValueError("Unsupported numeric-head format")
    with np.load(directory / "heads.npz", allow_pickle=False) as file:
        arrays = dict(file)
    return {name: {int(key): NumericHead(spec, arrays) for key, spec in group.items()}
            for name, group in metadata["heads"].items()}, {
                int(k): float(v) for k, v in metadata["offsets"].items()
            }
