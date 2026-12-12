"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Многослойный перцептрон NumPy, Adam и ранняя остановка по валидации.
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Ограничение аргумента предотвращает переполнение экспоненты."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def binary_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Средняя бинарная кросс-энтропия без добавки регуляризации."""
    p = np.clip(p.reshape(-1), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class DeepMLP:
    """Три скрытых ReLU-слоя; sigmoid оценивает вероятность фишинга."""

    def __init__(self, sizes: list[int], seed: int = 42):
        if len(sizes) != 5 or sizes[-1] != 1:
            raise ValueError("Ожидаются вход, три скрытых слоя и один выход.")
        self.sizes = list(sizes)
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.weights = [(rng.normal(0, np.sqrt(2 / a), (a, b))).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros((1, b), dtype=np.float32) for b in sizes[1:]]
        self.mean = np.zeros(sizes[0], dtype=np.float32)
        self.scale = np.ones(sizes[0], dtype=np.float32)

    def fit_scaler(self, x: np.ndarray) -> None:
        """Статистики вычисляются только по переданной обучающей выборке."""
        self.mean = x.mean(axis=0).astype(np.float32)
        self.scale = x.std(axis=0).astype(np.float32)
        self.scale[self.scale < 1e-6] = 1.0

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(x, dtype=np.float32) - self.mean) / self.scale, -8, 8).astype(np.float32)

    def _forward(self, x: np.ndarray):
        activations = [x]
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            activations.append(np.maximum(activations[-1] @ w + b, 0))
        logits = activations[-1] @ self.weights[-1] + self.biases[-1]
        probability = sigmoid(logits)
        activations.append(probability)
        return activations

    def predict_proba(self, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        if len(x) == 0:
            return np.empty(0, dtype=np.float32)
        output = []
        for start in range(0, len(x), batch_size):
            output.append(self._forward(self.transform(x[start:start + batch_size]))[-1].reshape(-1))
        return np.concatenate(output)

    def fit(self, x_train, y_train, x_val, y_val, *, epochs=30, batch_size=1024, learning_rate=0.001, l2=0.0001, patience=6):
        """Минимизировать BCE + λ/2 · Σ||W||²; test сюда не передается."""
        start = time.perf_counter()
        self.fit_scaler(x_train)
        x_train = self.transform(x_train)
        x_val = self.transform(x_val)
        y_train = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
        y_val = np.asarray(y_val, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        params = self.weights + self.biases
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        best, best_epoch, stale, step = float("inf"), 0, 0, 0
        best_state = [p.copy() for p in params]
        history = []
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            permutation = rng.permutation(len(x_train))
            total_loss = 0.0
            for offset in range(0, len(permutation), batch_size):
                index = permutation[offset:offset + batch_size]
                x, y = x_train[index], y_train[index]
                a = self._forward(x)
                total_loss += binary_loss(y.reshape(-1), a[-1]) * len(index)
                delta = (a[-1] - y) / len(index)
                # Для sigmoid и BCE производная по логиту равна (p − y) / N.
                gradients_w, gradients_b = [], []
                for layer in range(len(self.weights) - 1, -1, -1):
                    gradients_w.append(a[layer].T @ delta + l2 * self.weights[layer])
                    # Смещения не регуляризуются; производная ReLU равна индикатору h > 0.
                    gradients_b.append(delta.sum(axis=0, keepdims=True))
                    if layer:
                        delta = (delta @ self.weights[layer].T) * (a[layer] > 0)
                gradients = gradients_w[::-1] + gradients_b[::-1]
                step += 1
                for i, (parameter, gradient) in enumerate(zip(params, gradients)):
                    # Adam: первые и вторые моменты, затем поправка начального смещения.
                    first[i] *= 0.9
                    first[i] += 0.1 * gradient
                    second[i] *= 0.999
                    second[i] += 0.001 * gradient * gradient
                    corrected_first = first[i] / (1 - 0.9 ** step)
                    corrected_second = second[i] / (1 - 0.999 ** step)
                    parameter -= learning_rate * corrected_first / (np.sqrt(corrected_second) + 1e-8)
            val_p = np.concatenate([self._forward(x_val[j:j + 8192])[-1].reshape(-1) for j in range(0, len(x_val), 8192)])
            val_loss = binary_loss(y_val, val_p)
            row = {"epoch": epoch, "train_loss": total_loss / len(x_train), "validation_loss": val_loss, "validation_accuracy": float(np.mean((val_p >= .5) == y_val)), "seconds": time.perf_counter() - epoch_start}
            history.append(row)
            print(f"Эпоха={epoch} ошибка_обучения={row['train_loss']:.5f} ошибка_валидации={val_loss:.5f} точность_валидации={row['validation_accuracy']:.5f}", flush=True)
            if val_loss < best - 1e-5:
                best, best_epoch, stale = val_loss, epoch, 0
                best_state = [p.copy() for p in params]
            else:
                stale += 1
                if stale >= patience:
                    break
        for parameter, saved in zip(params, best_state):
            # Возвращаем веса лучшей валидационной эпохи, а не последней.
            parameter[:] = saved
        return {"history": history, "best_epoch": best_epoch, "best_validation_loss": best, "training_seconds": time.perf_counter() - start}

    def save(self, path: Path) -> None:
        data = {"sizes": np.asarray(self.sizes), "mean": self.mean, "scale": self.scale, "seed": np.asarray([self.seed])}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            data[f"w{i}"] = w
            data[f"b{i}"] = b
        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            model = cls(data["sizes"].tolist(), int(data["seed"][0]))
            model.mean, model.scale = data["mean"].copy(), data["scale"].copy()
            for i in range(len(model.weights)):
                model.weights[i] = data[f"w{i}"].copy()
                model.biases[i] = data[f"b{i}"].copy()
        return model

