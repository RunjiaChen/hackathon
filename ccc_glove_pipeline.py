"""Train a GloVe MLP against LLM valence/arousal labels using CCC loss.

CCC is optimized directly. The script performs source-stratified, text-grouped
model selection, keeps a held-out labeled split for evaluation, refits on all
labels and optionally writes predictions in a supplied submission template.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


GLOVE = [f"glove_mean_{i:02d}" for i in range(50)]
TARGET_COLUMNS = ["llm_valence", "llm_arousal"]
TARGET_NAMES = ["valence", "arousal"]


def text_group(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", str(text)).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def concordance_correlation(y_true, y_pred, eps=1e-8):
    """Population CCC, one value per output. Values are in [-1, 1]."""
    true_mean = y_true.mean(axis=0)
    pred_mean = y_pred.mean(axis=0)
    true_centered = y_true - true_mean
    pred_centered = y_pred - pred_mean
    covariance = np.mean(true_centered * pred_centered, axis=0)
    true_var = np.mean(true_centered ** 2, axis=0)
    pred_var = np.mean(pred_centered ** 2, axis=0)
    denominator = true_var + pred_var + (true_mean - pred_mean) ** 2
    return 2 * covariance / np.maximum(denominator, eps)


def ccc_loss_and_gradient(y_true, y_pred, eps=1e-8):
    """Bounded loss 1 - mean((CCC + 1) / 2), and its prediction gradient."""
    n, outputs = y_true.shape
    true_mean = y_true.mean(axis=0)
    pred_mean = y_pred.mean(axis=0)
    true_centered = y_true - true_mean
    pred_centered = y_pred - pred_mean
    covariance = np.mean(true_centered * pred_centered, axis=0)
    true_var = np.mean(true_centered ** 2, axis=0)
    pred_var = np.mean(pred_centered ** 2, axis=0)
    delta = pred_mean - true_mean
    denominator = np.maximum(true_var + pred_var + delta ** 2, eps)
    numerator = 2 * covariance
    d_numerator = 2 * true_centered / n
    d_denominator = (2 * pred_centered + 2 * delta) / n
    d_ccc = (d_numerator * denominator - numerator * d_denominator) / denominator ** 2
    gradient = -d_ccc / (2 * outputs)
    ccc = numerator / denominator
    loss = float(1 - np.mean((ccc + 1) / 2))
    return loss, gradient


class CCCMLP:
    """Small full-batch NumPy MLP with a sigmoid output and direct CCC loss."""

    def __init__(self, hidden, l2, seed, max_epochs=1500, patience=100,
                 learning_rate=0.01, min_delta=1e-5):
        self.hidden = tuple(hidden)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.learning_rate = float(learning_rate)
        self.min_delta = float(min_delta)

    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -30, 30)
        return 1 / (1 + np.exp(-x))

    def initialize(self, input_dim, output_dim):
        rng = np.random.default_rng(self.seed)
        dimensions = (input_dim, *self.hidden, output_dim)
        weights, biases = [], []
        for fan_in, fan_out in zip(dimensions[:-1], dimensions[1:]):
            limit = np.sqrt(6 / (fan_in + fan_out))
            weights.append(rng.uniform(-limit, limit, (fan_in, fan_out)))
            biases.append(np.zeros((1, fan_out)))
        return weights, biases

    def forward(self, x, weights, biases, cache=False):
        activations = [x]
        pre_activations = []
        value = x
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            z = value @ weight + bias
            pre_activations.append(z)
            if index == len(weights) - 1:
                value = self.sigmoid(z)
            else:
                value = np.tanh(z)
            activations.append(value)
        if cache:
            return value, (activations, pre_activations)
        return value

    def train_epoch(self, x, y, weights, biases, first_m, first_v, second_m, second_v, step):
        prediction, (activations, pre_activations) = self.forward(x, weights, biases, cache=True)
        loss, grad = ccc_loss_and_gradient(y, prediction)
        grad *= prediction * (1 - prediction)
        grad_weights = [None] * len(weights)
        grad_biases = [None] * len(biases)
        for layer in range(len(weights) - 1, -1, -1):
            grad_weights[layer] = activations[layer].T @ grad + self.l2 * weights[layer]
            grad_biases[layer] = grad.sum(axis=0, keepdims=True)
            if layer:
                grad = grad @ weights[layer].T
                grad *= 1 - np.tanh(pre_activations[layer - 1]) ** 2

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for layer in range(len(weights)):
            first_m[layer] = beta1 * first_m[layer] + (1 - beta1) * grad_weights[layer]
            first_v[layer] = beta2 * first_v[layer] + (1 - beta2) * grad_weights[layer] ** 2
            second_m[layer] = beta1 * second_m[layer] + (1 - beta1) * grad_biases[layer]
            second_v[layer] = beta2 * second_v[layer] + (1 - beta2) * grad_biases[layer] ** 2
            m_hat = first_m[layer] / (1 - beta1 ** step)
            v_hat = first_v[layer] / (1 - beta2 ** step)
            weights[layer] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            m_hat = second_m[layer] / (1 - beta1 ** step)
            v_hat = second_v[layer] / (1 - beta2 ** step)
            biases[layer] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        return loss, weights, biases, first_m, first_v, second_m, second_v

    def fit_with_validation(self, x, y, x_valid, y_valid):
        self.x_mean_ = x.mean(axis=0)
        self.x_scale_ = x.std(axis=0)
        self.x_scale_[self.x_scale_ < 1e-8] = 1.0
        x = (x - self.x_mean_) / self.x_scale_
        x_valid = (x_valid - self.x_mean_) / self.x_scale_
        weights, biases = self.initialize(x.shape[1], y.shape[1])
        first_m = [np.zeros_like(v) for v in weights]
        first_v = [np.zeros_like(v) for v in weights]
        second_m = [np.zeros_like(v) for v in biases]
        second_v = [np.zeros_like(v) for v in biases]
        best_score = -np.inf
        best_state = None
        best_epoch = 0
        stale_epochs = 0
        for epoch in range(1, self.max_epochs + 1):
            _, weights, biases, first_m, first_v, second_m, second_v = self.train_epoch(
                x, y, weights, biases, first_m, first_v, second_m, second_v, epoch)
            valid_prediction = self.forward(x_valid, weights, biases)
            score = float(np.mean(concordance_correlation(y_valid, valid_prediction)))
            if score > best_score + self.min_delta:
                best_score = score
                best_epoch = epoch
                best_state = ([value.copy() for value in weights],
                              [value.copy() for value in biases])
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= self.patience:
                break
        self.weights_, self.biases_ = best_state
        self.best_epoch_ = best_epoch
        self.best_validation_ccc_ = best_score
        return self

    def fit_epochs(self, x, y, epochs):
        self.x_mean_ = x.mean(axis=0)
        self.x_scale_ = x.std(axis=0)
        self.x_scale_[self.x_scale_ < 1e-8] = 1.0
        x = (x - self.x_mean_) / self.x_scale_
        weights, biases = self.initialize(x.shape[1], y.shape[1])
        first_m = [np.zeros_like(v) for v in weights]
        first_v = [np.zeros_like(v) for v in weights]
        second_m = [np.zeros_like(v) for v in biases]
        second_v = [np.zeros_like(v) for v in biases]
        for epoch in range(1, int(epochs) + 1):
            _, weights, biases, first_m, first_v, second_m, second_v = self.train_epoch(
                x, y, weights, biases, first_m, first_v, second_m, second_v, epoch)
        self.weights_, self.biases_ = weights, biases
        self.best_epoch_ = int(epochs)
        return self

    def predict(self, x):
        x = (np.asarray(x, dtype=float) - self.x_mean_) / self.x_scale_
        return self.forward(x, self.weights_, self.biases_)


def load_labeled(paths):
    usecols = ["id", "clean_text", "source", *GLOVE, *TARGET_COLUMNS]
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = [pd.read_csv(path, usecols=usecols, dtype={"id": "string"})
              for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError("Labeled IDs must be present and unique.")
    if frame[["clean_text", "source"]].isna().any().any():
        raise ValueError("Labeled text and source are required for grouped validation.")
    if frame[TARGET_COLUMNS + GLOVE].isna().any().any():
        raise ValueError("Labels and GloVe inputs must not be missing.")
    y = frame[TARGET_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise ValueError("llm_valence and llm_arousal must be finite values in [0, 1].")
    x = frame[GLOVE].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("GloVe inputs must be finite.")
    frame["text_group"] = frame.clean_text.map(text_group)
    return frame, x, y


def split_labeled(frame, seed):
    groups = frame.text_group.to_numpy()
    sources = frame.source.fillna("unknown").astype(str).to_numpy()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    development, holdout = next(outer.split(frame, sources, groups))
    inner_frame = frame.iloc[development]
    inner_groups = groups[development]
    inner_sources = sources[development]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    fit_local, validation_local = next(inner.split(inner_frame, inner_sources, inner_groups))
    return development[fit_local], development[validation_local], holdout


def candidates(args):
    return [
        {"name": "mlp_4_l2_0.01", "hidden": (4,), "l2": 0.01},
        {"name": "mlp_8_l2_0.01", "hidden": (8,), "l2": 0.01},
        {"name": "mlp_16_l2_0.01", "hidden": (16,), "l2": 0.01},
        {"name": "mlp_8_l2_0.1", "hidden": (8,), "l2": 0.1},
        {"name": "mlp_16x8_l2_0.1", "hidden": (16, 8), "l2": 0.1},
    ]


def normalized_similarity(ccc):
    """Map standard CCC [-1,1] to a bounded similarity [0,1]."""
    return (np.asarray(ccc) + 1) / 2


def evaluate(frame, indices, y_true, y_pred, split, model_name):
    ccc = concordance_correlation(y_true[indices], y_pred)
    rows = []
    for j, target in enumerate(TARGET_NAMES):
        rows.append({
            "split": split, "model": model_name, "source": "ALL", "target": target,
            "n": len(indices), "ccc": ccc[j],
            "ccc_similarity_0_1": normalized_similarity(ccc[j]).item(),
        })
        for source in sorted(frame.iloc[indices].source.unique()):
            local = frame.iloc[indices].source.to_numpy() == source
            local_ccc = concordance_correlation(y_true[indices][local, j:j + 1],
                                                y_pred[local, j:j + 1])[0]
            rows.append({
                "split": split, "model": model_name, "source": source, "target": target,
                "n": int(local.sum()), "ccc": local_ccc,
                "ccc_similarity_0_1": normalized_similarity(local_ccc).item(),
            })
    return rows


def run(args):
    frame, x, y = load_labeled(args.labels)
    fit_indices, validation_indices, holdout_indices = split_labeled(frame, args.seed)
    specs = candidates(args)
    validation_rows = []
    selected = None
    best_selection_score = -np.inf
    for spec in specs:
        seed = args.seed + sum(spec["hidden"]) + int(spec["l2"] * 1000)
        model = CCCMLP(spec["hidden"], spec["l2"], seed, args.max_epochs, args.patience)
        model.fit_with_validation(
            x[fit_indices], y[fit_indices],
            x[validation_indices], y[validation_indices])
        prediction = model.predict(x[validation_indices])
        scores = concordance_correlation(y[validation_indices], prediction)
        selection_score = float(np.mean(scores))
        validation_rows.extend(evaluate(frame, validation_indices, y, prediction,
                                        "validation", spec["name"]))
        if selection_score > best_selection_score:
            selected = spec
            best_selection_score = selection_score
        spec["selected_epochs"] = model.best_epoch_
        spec["validation_mean_ccc"] = selection_score
        spec["validation_valence_ccc"] = float(scores[0])
        spec["validation_arousal_ccc"] = float(scores[1])
        print(f"{spec['name']}: validation CCC V={scores[0]:.4f}, A={scores[1]:.4f}, "
              f"mean={selection_score:.4f}, best_epoch={model.best_epoch_}", flush=True)

    # Keep a simple constant baseline to contextualize the held-out CCC.
    train_mean = y[fit_indices].mean(axis=0)
    baseline_prediction = np.tile(train_mean, (len(holdout_indices), 1))
    final_model = CCCMLP(
        selected["hidden"], selected["l2"],
        args.seed + 10000 + sum(selected["hidden"]), args.max_epochs, args.patience)
    refit_indices = np.concatenate([fit_indices, validation_indices])
    final_model.fit_epochs(x[refit_indices], y[refit_indices], selected["selected_epochs"])
    holdout_prediction = final_model.predict(x[holdout_indices])

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validation_rows).to_csv(output / "validation_ccc.csv", index=False)
    holdout_rows = evaluate(frame, holdout_indices, y, holdout_prediction,
                            "holdout", selected["name"])
    holdout_rows.extend(evaluate(frame, holdout_indices, y, baseline_prediction,
                                 "holdout", "training_mean"))
    pd.DataFrame(holdout_rows).to_csv(output / "holdout_ccc.csv", index=False)
    split = frame[["id", "source", "text_group"]].copy()
    split["split"] = "train"
    split.loc[validation_indices, "split"] = "validation"
    split.loc[holdout_indices, "split"] = "holdout"
    split.to_csv(output / "label_split.csv", index=False)

    # Final production model uses all available LLM labels with the selected
    # architecture and epoch count. This model is used only for test prediction.
    production_model = CCCMLP(
        selected["hidden"], selected["l2"],
        args.seed + 20000 + sum(selected["hidden"]), args.max_epochs, args.patience)
    production_model.fit_epochs(x, y, selected["selected_epochs"])
    joblib.dump(production_model, output / "glove_ccc_model.joblib", compress=3)
    metadata = {
        "feature_columns": GLOVE,
        "target_columns": TARGET_COLUMNS,
        "target_ranges": "[0, 1]",
        "training_files": [str(path) for path in args.labels],
        "training_rows": len(frame),
        "fit_rows": len(fit_indices),
        "validation_rows": len(validation_indices),
        "holdout_rows": len(holdout_indices),
        "selected_architecture": selected,
        "loss": "1 - mean((CCC + 1) / 2) over valence and arousal, bounded in [0,1]",
        "reported_ccc": "Standard CCC ranges from -1 to 1. ccc_similarity_0_1 maps it to [0,1].",
        "validation_selection": "Maximum mean standard CCC over the two targets.",
        "seed": args.seed,
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.test and args.template:
        predict_test(production_model, args.test, args.template, output / "submission.csv",
                     args.chunk_size)
    elif args.test or args.template:
        raise ValueError("Provide both --test and --template.")
    print("Holdout scores:")
    print(pd.DataFrame(holdout_rows).query("source == 'ALL'")[
        ["model", "target", "n", "ccc", "ccc_similarity_0_1"]
    ].to_string(index=False))
    if args.test and args.template:
        print(f"Submission: {(output / 'submission.csv').resolve()}")


def predict_test(model, test_path, template_path, output_path, chunk_size):
    template = pd.read_csv(template_path, dtype={"id": "string"})
    if "id" not in template or template.id.isna().any() or template.id.duplicated().any():
        raise ValueError("Template must have unique nonmissing IDs.")
    submission_columns = [column for column in template.columns if column != "id"]
    if len(submission_columns) != 2:
        raise ValueError("Template must contain id plus exactly two target columns.")
    positions = pd.Index(template.id)
    predictions = np.full((len(template), 2), np.nan)
    seen = np.zeros(len(template), dtype=bool)
    with pd.read_csv(test_path, dtype={"id": "string"}, chunksize=chunk_size) as chunks:
        for chunk in chunks:
            if chunk.id.isna().any() or chunk.id.duplicated().any():
                raise ValueError("Test IDs must be unique and nonmissing.")
            missing = set(GLOVE) - set(chunk.columns)
            if missing:
                raise ValueError(f"Test file lacks GloVe features: {sorted(missing)}")
            indices = positions.get_indexer(chunk.id)
            if (indices < 0).any() or seen[indices].any():
                raise ValueError("Test and template IDs differ or test IDs repeat.")
            x = chunk[GLOVE].to_numpy(dtype=float)
            if not np.isfinite(x).all():
                raise ValueError("Test GloVe features must be finite.")
            predictions[indices] = model.predict(x)
            seen[indices] = True
    if not seen.all() or not np.isfinite(predictions).all():
        raise ValueError("Prediction did not cover every template ID.")
    result = template.copy()
    # Keep the competition template's expected output names; the model itself
    # was trained against llm_valence / llm_arousal in the labeled file.
    result[submission_columns] = predictions
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", nargs="+",
                        default=["train_labeled_en.csv", "train_labeled_fr.csv"])
    parser.add_argument("--test", default="x_test_final.csv")
    parser.add_argument("--template", default="y_test_zero.csv")
    parser.add_argument("--output", default="output/glove_ccc_multilingual")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--chunk-size", type=int, default=20000)
    parser.add_argument("--no-predict", action="store_true")
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1 or args.chunk_size < 1:
        parser.error("max-epochs, patience and chunk-size must be positive")
    if args.no_predict:
        args.test = None
        args.template = None
    run(args)


if __name__ == "__main__":
    main()
