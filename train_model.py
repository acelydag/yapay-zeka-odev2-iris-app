"""
Iris Veri Seti Üzerinde Çoklu Model Karşılaştırması ve En İyi Modelin Eğitimi
Yapay Zekaya Giriş - Ödev 2
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ARTIFACTS_DIR = Path(__file__).parent / "model_artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def train_and_save() -> dict:
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    feature_names = list(iris.feature_names)
    target_names = list(iris.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, max_depth=5, random_state=42
                    ),
                ),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison = {}

    for name, pipe in candidates.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        test_f1 = float(f1_score(y_test, y_pred, average="macro"))
        comparison[name] = {
            "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
            "cv_std_accuracy": round(float(cv_scores.std()), 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
        }

    # En yüksek test doğruluğu ve CV ortalamasına sahip modeli seç
    best_name = max(
        comparison.keys(),
        key=lambda k: (comparison[k]["test_accuracy"], comparison[k]["cv_mean_accuracy"]),
    )
    best_pipeline = candidates[best_name]
    y_pred_best = best_pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best).tolist()
    report = classification_report(
        y_test, y_pred_best, target_names=target_names, output_dict=True
    )

    # Veri seti özellik istatistikleri (arayüz doğrulama ve referans için)
    feature_stats = {}
    for col in feature_names:
        feature_stats[col] = {
            "min": round(float(X[col].min()), 2),
            "max": round(float(X[col].max()), 2),
            "mean": round(float(X[col].mean()), 2),
            "std": round(float(X[col].std()), 2),
        }

    # Örnek sınıflar (arayüzde her tıklamada farklı ama sınıfa özgü gerçekçi örnekler için)
    sample_examples = {}
    sample_pools = {}
    for idx, cls_name in enumerate(target_names):
        cls_rows = X[y == idx]
        median_row = cls_rows.median()
        sample_examples[cls_name] = {
            col: round(float(median_row[col]), 2) for col in feature_names
        }
        # Sınıf ortalamasına yakın ve modelin yüksek güvenle doğru tahmin ettiği benzersiz örnekler
        cls_mean = cls_rows.mean()
        cls_std = cls_rows.std().replace(0, 1.0)
        z_dist = (((cls_rows - cls_mean) / cls_std) ** 2).sum(axis=1)
        probs = best_pipeline.predict_proba(cls_rows)[:, idx]
        preds = best_pipeline.predict(cls_rows)

        scored = cls_rows.copy()
        scored["_z"] = z_dist
        scored["_prob"] = probs
        scored["_pred"] = preds
        # Doğru tahmin edilen, güveni >= 0.85 olanları merkeze yakınlığa göre sırala
        valid = scored[(scored["_pred"] == idx) & (scored["_prob"] >= 0.85)].sort_values("_z")
        pool = []
        seen = set()
        for _, row in valid.iterrows():
            entry = {col: round(float(row[col]), 2) for col in feature_names}
            sig = tuple(entry.values())
            if sig not in seen:
                seen.add(sig)
                pool.append(entry)
            if len(pool) >= 12:
                break
        sample_pools[cls_name] = pool if pool else [sample_examples[cls_name]]

    metadata = {
        "dataset": "Iris (scikit-learn / UCI ML Repository)",
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "target_names": target_names,
        "best_model_name": best_name,
        "model_comparison": comparison,
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_stats": feature_stats,
        "sample_examples": sample_examples,
        "sample_pools": sample_pools,
    }

    model_path = ARTIFACTS_DIR / "iris_model.joblib"
    meta_path = ARTIFACTS_DIR / "model_metadata.json"

    joblib.dump(best_pipeline, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"En iyi model: {best_name}")
    print(f"Model kaydedildi: {model_path}")
    print(f"Metrikler kaydedildi: {meta_path}")
    for name, scores in comparison.items():
        print(
            f"  - {name}: CV={scores['cv_mean_accuracy']:.4f} (±{scores['cv_std_accuracy']:.4f}), "
            f"Test Acc={scores['test_accuracy']:.4f}, Macro F1={scores['test_macro_f1']:.4f}"
        )
    return metadata


if __name__ == "__main__":
    train_and_save()
