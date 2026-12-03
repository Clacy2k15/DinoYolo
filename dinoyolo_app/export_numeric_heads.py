# 將雜湊鎖定的原始分類頭轉成可由 NumPy 載入的 JSON 和陣列。
"""Convert SHA-256-pinned, trusted original heads in their native sklearn environment."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from .numeric_heads import NumericHead, SOURCE_NAMES


# 逐一轉換支援的模型類型，保留推論所需的係數、類別順序與前處理參數。
def convert(head, prefix, arrays, *, scaler=None):
    from sklearn import __version__
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if isinstance(head, Pipeline):
        transformer, head = [step for _, step in head.steps]
        if isinstance(transformer, ColumnTransformer):
            scalers = [(np.arange(transformer.n_features_in_)[columns], transform)
                       for _, transform, columns in transformer.transformers_ if isinstance(transform, StandardScaler)]
            if sum(len(columns) for columns, _ in scalers) != transformer.n_features_in_:
                raise ValueError("Unexpected ROI feature transformer")
        else:
            scalers = [(np.arange(transformer.n_features_in_), transformer)]
    elif scaler is not None:
        scalers = [(np.arange(scaler.n_features_in_), scaler)]
    else:
        scalers = []

    # Newer StandardScaler versions cast their fitted statistics to the input
    # dtype before applying the two in-place operations.
    release = tuple(int(part) for part in __version__.split(".")[:2])
    spec = dict(prefix=prefix, transform=[], scale_in_input_dtype=release >= (1, 9))

    def save(key, value):
        arrays[f"{prefix}_{key}"] = np.asarray(value)

    for i, (columns, transform) in enumerate(scalers):
        if not isinstance(transform, StandardScaler):
            raise TypeError(type(transform))
        spec["transform"].append(columns.tolist())
        save(f"mean{i}", transform.mean_ if transform.with_mean else np.zeros(len(columns)))
        save(f"scale{i}", transform.scale_ if transform.with_std else np.ones(len(columns)))
    save("classes", head.classes_)
    if isinstance(head, HistGradientBoostingClassifier):
        if head.is_categorical_ is not None and np.any(head.is_categorical_):
            raise ValueError("Categorical gradient-boosted trees are unsupported")
        spec.update(kind="tree", iterations=len(head._predictors))
        save("baseline", head._baseline_prediction)
        for i, trees in enumerate(head._predictors):
            for j, tree in enumerate(trees):
                save(f"tree{i}_{j}", tree.nodes)
    elif isinstance(head, LogisticRegression):
        spec.update(kind="linear", ovr=getattr(head, "multi_class", None) == "ovr"
                    or head.solver == "liblinear")
        save("coef", head.coef_)
        save("intercept", head.intercept_)
    else:
        raise TypeError(f"Unexpected estimator {type(head)}")
    return spec


# 用原始模型和數值版比較預測結果，再輸出凍結的參數與驗證資料。
def export(source: Path, output: Path, pins: dict) -> dict:
    arrays, specs, errors = {}, {}, {}
    offsets = {}
    for name in SOURCE_NAMES:
        filename = name + ".pkl"
        path = source / filename
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pins[filename]:
                raise ValueError(f"Original SHA-256 differs for {path}")
            stream.seek(0)
            original = pickle.load(stream)
        scaler = None
        if name == "fusion":
            fusion = original["G1_A_d12head"]
            original = {0: fusion["estimator"]}
            scaler = fusion["scaler"]
            offsets = fusion["offsets"]
        elif name in ("B1_verifier", "E2_verifier"):
            original = {0: original}
        group = specs[name] = {}
        for k, head in sorted(original.items()):
            key = f"{name}_{k}"
            spec = group[int(k)] = convert(head, key, arrays, scaler=scaler)
            numeric = NumericHead(spec, arrays)
            width = (scaler or head).n_features_in_
            rng = np.random.default_rng(2026)
            test = rng.normal(size=(256, width))
            if spec["transform"]:
                for i, columns in enumerate(spec["transform"]):
                    test[:, columns] *= numeric.array(f"scale{i}")
                    test[:, columns] += numeric.array(f"mean{i}")
            limit = 0.
            for dtype in (np.float32, np.float64):
                probe = test.astype(dtype)
                reference = scaler.transform(probe) if scaler is not None else probe
                a = head.decision_function(reference)
                b = numeric.decision_function(probe)
                if scaler is not None:
                    # The frozen routing call evaluates product slot 0 before P1.
                    a = (a.astype(np.float64) + offsets.get(0, 0.)).astype(np.float32)
                    b = (b.astype(np.float64) + offsets.get(0, 0.)).astype(np.float32)
                limit = max(limit, float(np.max(np.abs(a - b))),
                            float(np.max(np.abs(head.predict_proba(reference) - numeric.predict_proba(probe)))))
                if not np.array_equal(head.predict(reference), numeric.predict(probe)):
                    raise ValueError(f"Decision mismatch for {key}")
            if not limit < 1e-6:
                raise ValueError(f"Numerical mismatch for {key}: {limit}")
            errors[key] = limit
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "heads.npz", **arrays)
    receipt = dict(max_abs_diff=max(errors.values()), decision_agreement=1.0, per_head=errors)
    (output / "heads.json").write_text(json.dumps(dict(version=1, heads=specs,
                                                       offsets={int(k): float(v) for k, v in offsets.items()},
                                                       verification=receipt), indent=2), encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the five trusted .pkl files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pins", required=True, type=Path, help="JSON mapping filename to original SHA-256")
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output, json.loads(args.pins.read_text(encoding="utf-8"))),
                     indent=2))


if __name__ == "__main__":
    main()
