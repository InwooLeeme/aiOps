"""시간순 분리, 검증 기준선 게이트, 동일 버전 아티팩트로 태양광 LSTM을 학습합니다."""

import argparse
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from data import capacity, weather
from data.daily_features import (
    SEQ_LEN,
    SolarScaler,
    load_rows,
    parse_timestamp,
    sample_windows,
)

from serving_app import diagnosis, fallback, reference, regional, registry
from serving_app.config import (
    BASE_EPOCHS,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_LR,
    MIN_IMPROVEMENT,
    MODEL_DIR,
    MODEL_NAME,
    PROJECT_ROOT,
    SEED,
    VALIDATION_SIZE,
    VALIDATION_SPAN_DAYS,
)
from serving_app.evaluation import wape_pct
from serving_app.monitoring.drift_detector import (
    THRESHOLD_PERCENTILE,
    calibrate_wape_threshold,
)


def evaluate_predictions(y_true, y_pred, timestamps) -> dict:
    truth, prediction = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if not len(truth) or len(truth) != len(prediction) or len(truth) != len(timestamps):
        raise ValueError("평가 정답·예측·시간의 길이가 같고 비어 있지 않아야 합니다")
    errors = prediction - truth
    if not np.isfinite(errors).all():
        raise ValueError("평가에 유한하지 않은 발전량이 있습니다")
    monthly = {}
    for month in sorted({t[:7] for t in timestamps}):
        mask = np.asarray([t.startswith(month) for t in timestamps])
        monthly[month] = {
            "wape_pct": wape_pct(truth[mask], prediction[mask]),
            "mae": float(np.mean(np.abs(errors[mask]))),
            "rmse": float(np.sqrt(np.mean(errors[mask] ** 2))),
            "n_samples": int(mask.sum()),
        }
    return {
        "monthly": monthly,
        "wape_pct": wape_pct(truth, prediction),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "n_samples": len(truth),
    }


def passes_gate(
    candidate: float, baselines: dict, incumbent: float | None = None
) -> bool:
    """두 기준 예측보다 낮고, 기존 모델보다는 MIN_IMPROVEMENT 이상 낮아야 한다."""
    limits = list(baselines.values())
    if incumbent is not None:
        # 14일 표본의 우연한 차이로 운영 모델이 바뀌지 않게 한다.
        limits.append(incumbent * (1 - MIN_IMPROVEMENT))
    return bool(
        limits
        and all(math.isfinite(v) and v >= 0 for v in [candidate, *limits])
        and candidate < min(limits)
    )


def _partition(windows, scaler):
    # Transform each historical point once: adjacent 14-day windows share most rows.
    transformed = {}
    inputs, targets, timestamps, persistence, weekly_mean = [], [], [], [], []
    for window, target in windows:
        extra = []
        if scaler.uses_forecast:
            forecast = weather.lookup(target["timestamp"])
            if forecast is None:
                continue  # 예보가 없는 날짜를 다른 값으로 채우지 않는다.
            extra = scaler.transform_forecast(
                forecast, window[-1]["capacity_mw"], target["timestamp"]
            )
        for point in window:
            key = point["timestamp"]
            if key not in transformed:
                transformed[key] = scaler.transform_point(point)
        inputs.append([transformed[p["timestamp"]] + extra for p in window])
        targets.append(target["generation_mwh"])
        timestamps.append(target["timestamp"])
        persistence.append(window[-1]["generation_mwh"])
        weekly_mean.append(float(np.mean([r["generation_mwh"] for r in window[-7:]])))
    return {
        "X": np.asarray(inputs, dtype="float32"),
        "y": np.asarray(targets),
        "timestamps": timestamps,
        "persistence": persistence,
        "weekly_mean": weekly_mean,
    }


def prepare_training_data(rows: list[dict]) -> dict:
    scope = capacity.configured()
    rows = sorted(rows, key=lambda r: r["timestamp"])
    fitting = [r for r in rows if r["timestamp"] < "2023-01-01"]
    if not fitting:
        raise ValueError("2023년 이전 학습 데이터가 필요합니다")
    vectors = [
        weather.feature_vector(
            forecast, scope.apply(target["timestamp"], window[-1]["capacity_mw"])
        )
        for window, target in sample_windows(fitting)
        if (forecast := weather.lookup(target["timestamp"]))
    ]
    if not vectors:
        raise ValueError("학습 기간의 기상예보가 필요합니다")
    scaler = SolarScaler().fit(fitting, vectors, scope)
    groups = {"train": [], "validation": [], "test": []}
    for window, target in sample_windows(rows):
        timestamp = target["timestamp"]
        split = (
            "train"
            if timestamp < "2023-01-01"
            else "validation"
            if timestamp < "2024-01-01"
            else "test"
            if timestamp < "2025-01-01"
            else None
        )
        if split:
            groups[split].append((window, target))
    if any(not groups[key] for key in ("train", "validation", "test")):
        raise ValueError(
            "2023년 이전 학습·2023년 검증·2024년 테스트 시퀀스가 모두 필요합니다"
        )
    return {
        "scaler": scaler,
        **{name: _partition(group, scaler) for name, group in groups.items()},
    }


def split_selection_validation(partition):
    """2023년 전반은 조기 종료/후보 선택, 후반은 최종 게이트에만 사용한다."""
    masks = [
        np.asarray([t < "2023-07-01" for t in partition["timestamps"]]),
        np.asarray([t >= "2023-07-01" for t in partition["timestamps"]]),
    ]
    if not all(mask.any() for mask in masks):
        raise ValueError("2023년 전반 선택 구간과 후반 검증 구간이 모두 필요합니다")
    return tuple(
        {
            key: np.asarray(value)[mask].tolist()
            if key == "timestamps"
            else np.asarray(value)[mask]
            for key, value in partition.items()
        }
        for mask in masks
    )


def _predictions(model, partition, scaler):
    values = model.predict(partition["X"], batch_size=256, verbose=0).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("모델이 유한한 발전량을 반환하지 않았습니다")
    return [max(0.0, scaler.inverse_target(float(value))) for value in values]


def _evaluate(model, partition, scaler):
    args = (
        partition["y"],
        _predictions(model, partition, scaler),
        partition["timestamps"],
    )
    result = {"model": evaluate_predictions(*args)}
    for name in ("persistence", "weekly_mean"):
        result[name] = evaluate_predictions(
            partition["y"], partition[name], partition["timestamps"]
        )
    return result


def _evaluate_regional(model, data: dict) -> dict:
    """지역 모델과 기준 예측을 같은 날짜에서 평가한다."""
    predicted = {
        "model": model.predict_many(data["samples"]),
        "persistence": data["persistence"],
        "weekly_mean": data["weekly_mean"],
    }
    return {
        name: evaluate_predictions(data["y"], values, data["timestamps"])
        for name, values in predicted.items()
    }


def _regional_partitions(rows, model, prepared) -> dict:
    """Ridge·LSTM 후보와 같은 날짜, 같은 기준 예측을 쓰는 지역 모델 평가 자료."""
    samples = {
        s.timestamp: s
        for s in fallback.samples(rows, model.reference, model.version, model.scope)
    }
    result = {}
    for name in ("selection", "validation", "test"):
        partition = prepared[name]
        data = {
            key: list(partition[key])
            for key in ("timestamps", "y", "persistence", "weekly_mean")
        }
        data["samples"] = [samples.get(stamp) for stamp in data["timestamps"]]
        if None in data["samples"]:
            return {}  # 같은 날짜로 비교할 수 없으면 후보에서 제외한다.
        result[name] = data
    return result


def _wape_threshold(model, scaler, *partitions):
    """가중치 학습에 쓰지 않은 구간들을 이어 14일 WAPE 감지 기준을 정한다."""
    records = [
        {"timestamp": timestamp, "actual": float(actual), "predicted": predicted}
        for partition in partitions
        for timestamp, actual, predicted in zip(
            partition["timestamps"],
            partition["y"],
            _predictions(model, partition, scaler),
            strict=True,
        )
    ]
    return calibrate_wape_threshold(records)


def _fit(model, scaler, train, validation, epochs):
    from tensorflow import keras

    if epochs < 1:
        raise ValueError("epochs는 1 이상이어야 합니다")
    model.fit(
        train["X"],
        np.asarray([scaler.scale_target(v) for v in train["y"]], dtype="float32"),
        validation_data=(
            validation["X"],
            np.asarray(
                [scaler.scale_target(v) for v in validation["y"]], dtype="float32"
            ),
        ),
        epochs=epochs,
        batch_size=128,
        shuffle=False,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ],
    )


def _fallback_metadata(model, threshold, validation) -> dict:
    return {
        **model.to_dict(),
        "drift_threshold_wape_pct": threshold,
        "validation_rmse": model.rmse(validation) if validation else None,
    }


def _train_fallback(rows, version=fallback.VERSION) -> dict:
    scope = capacity.configured()
    past = [r for r in rows if r["timestamp"] < "2023-01-01"]
    weights = reference.fit_weights(past, scope)
    data = fallback.samples(rows, weights, version, scope)
    train = [s for s in data if s.timestamp < "2023-01-01"]
    selection = [s for s in data if "2023-01-01" <= s.timestamp < "2023-07-01"]
    validation = [s for s in data if "2023-07-01" <= s.timestamp < "2024-01-01"]
    model = fallback.fit(train, selection, weights, version, scope)
    threshold = calibrate_wape_threshold(model.records(selection + validation))
    return _fallback_metadata(model, threshold, validation)


def _day_ahead_threshold(model, rows) -> float | None:
    """실제 운영과 가까운 하루 전 예보로 2024년 14건 구간의 WAPE 기준을 정한다."""
    data = fallback.samples(
        rows,
        model.reference,
        model.version,
        model.scope,
        lookup=weather.lookup_day_ahead,
    )
    return calibrate_wape_threshold(model.records(data))


def _refit_fallback(rows, incumbent, selection_cutoff, cutoff) -> dict | None:
    """최근 자료로 다시 적합하되 선택 구간에서 기존보다 나을 때만 바꾼다."""
    current = fallback.FallbackModel.from_metadata(incumbent.metadata)
    if current is None:
        return None
    if current.version != fallback.VERSION:
        return incumbent.metadata["fallback"]
    data = fallback.samples(rows, current.reference, current.version, current.scope)
    train = [s for s in data if s.timestamp < selection_cutoff]
    selection = [s for s in data if selection_cutoff <= s.timestamp < cutoff]
    validation = [s for s in data if s.timestamp >= cutoff]
    if not train or not selection:
        return incumbent.metadata["fallback"]
    refitted = fallback.fit(
        train, selection, current.reference, current.version, current.scope
    )
    chosen = min((current, refitted), key=lambda model: model.rmse(selection))
    threshold = incumbent.metadata["fallback"].get("drift_threshold_wape_pct")
    return _fallback_metadata(chosen, threshold, validation)


def _metadata(train, validation, metrics, epochs, mode, wape_threshold, scaler):
    return {
        "training_end": train["timestamps"][-1],
        "training_start": train["timestamps"][0],
        "validation_start": validation["timestamps"][0],
        "validation_end": validation["timestamps"][-1],
        "error_threshold_mwh": max(1e-6, 1.5 * metrics["validation"]["model"]["rmse"]),
        "drift_threshold_mwh": max(1e-6, 1.5 * metrics["validation"]["model"]["rmse"]),
        "drift_threshold_wape_pct": wape_threshold,
        "validation_metrics": metrics["validation"]["model"],
        "gate_baseline_rmse": min(
            metrics["validation"][name]["rmse"]
            for name in ("persistence", "weekly_mean")
        ),
        "threshold_rule": (
            f"p{THRESHOLD_PERCENTILE} of rolling 14-day WAPE on held-out periods; "
            "regional models use 2024 day-ahead forecasts; "
            "fine-tuned models inherit it; falls back to 1.5 * validation RMSE"
        ),
        "feature_columns": scaler.features,
        "capacity_scope": scaler.scope.to_dict(),
        "seq_len": SEQ_LEN,
        "unit": "MWh",
        "granularity": "daily",
        "target": "next_day_generation_mwh",
        "region": "제주",
        "timezone": "Asia/Seoul",
        "metrics": metrics,
        "seed": SEED,
        "epochs": epochs,
        "mode": mode,
    }


def save_bundle(model, scaler, metadata: dict, directory: Path) -> dict:
    from serving_app.model_loader import artifact_hash

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Metadata is committed last; hashes make interrupted or mixed bundles fail closed.
    with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
        temp = Path(temporary)
        model.save(temp / "model.keras")
        scaler.save(temp / "scaler.json")
        metadata = {
            **metadata,
            "feature_columns": scaler.features,
            "seq_len": SEQ_LEN,
            "unit": "MWh",
            "granularity": "daily",
            "target": "next_day_generation_mwh",
        }
        metadata["artifact_sha256"] = {
            name: artifact_hash(temp / name) for name in ("model.keras", "scaler.json")
        }
        if metadata.get("version") == "solar-local":
            metadata["version"] = (
                f"solar-local-{metadata['artifact_sha256']['model.keras'][:12]}"
            )
        (temp / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        for name in ("model.keras", "scaler.json", "metadata.json"):
            os.replace(temp / name, directory / name)
    return metadata


def select_daily_candidate(model, scaler, train, selection):
    """후보·규제 강도는 앞선 선택 구간으로만 결정한다."""
    from serving_app.daily_residual import fit_daily_residual
    from serving_app.lstm_model import build_daily_residual

    scores = {"lstm_or_fine_tune": _evaluate(model, selection, scaler)["model"]}
    selected, selected_alpha = "lstm_or_fine_tune", None
    for alpha in (0.01, 0.1, 1.0, 10.0):
        candidate = build_daily_residual(train["X"].shape[-1])
        fit_daily_residual(candidate, scaler, train, alpha=alpha)
        name = f"daily_ridge_{alpha:g}"
        scores[name] = _evaluate(candidate, selection, scaler)["model"]
        if scores[name]["rmse"] < scores[selected]["rmse"]:
            model, selected, selected_alpha = candidate, name, alpha
    return model, selected, selected_alpha, scores


def _train(rows, epochs):
    from tensorflow import keras

    from serving_app.lstm_model import build_model

    keras.utils.set_random_seed(SEED)
    prepared = prepare_training_data(rows)
    selection, validation_partition = split_selection_validation(prepared["validation"])
    prepared["selection"] = selection
    prepared["validation"] = validation_partition
    model = build_model(n_features=prepared["train"]["X"].shape[-1])
    _fit(model, prepared["scaler"], prepared["train"], selection, epochs)
    model, selected, alpha, candidates = select_daily_candidate(
        model, prepared["scaler"], prepared["train"], selection
    )
    fallback_metadata = _train_fallback(rows)
    regional_model = fallback.FallbackModel.from_metadata(
        {"fallback": fallback_metadata}
    )
    day_ahead = _day_ahead_threshold(regional_model, rows)
    if day_ahead is not None:
        fallback_metadata["drift_threshold_wape_pct"] = day_ahead
    regional_data = _regional_partitions(rows, regional_model, prepared)
    use_regional = False
    if regional_data:
        score = _evaluate_regional(regional_model, regional_data["selection"])["model"]
        use_regional = score["rmse"] < candidates[selected]["rmse"]
        candidates = {**candidates, regional.MODEL_TYPE: score}

    def evaluate(name):
        if use_regional:
            return _evaluate_regional(regional_model, regional_data[name])
        return _evaluate(model, prepared[name], prepared["scaler"])

    validation = evaluate("validation")
    promoted = passes_gate(
        validation["model"]["rmse"],
        {k: validation[k]["rmse"] for k in ("persistence", "weekly_mean")},
    )
    # Test is only reported after fitting and the validation-only gate decision.
    metrics = {
        "validation": validation,
        "test": evaluate("test"),
    }
    metadata = _metadata(
        prepared["train"],
        prepared["validation"],
        metrics,
        epochs,
        "scratch",
        fallback_metadata["drift_threshold_wape_pct"]
        if use_regional
        else _wape_threshold(
            model, prepared["scaler"], selection, prepared["validation"]
        ),
        prepared["scaler"],
    )
    metadata.update(
        selected_candidate=selected,
        residual_alpha=alpha,
        selection_candidates=candidates,
    )
    metadata["fallback"] = fallback_metadata
    prepared["example"] = prepared["train"]["X"][:1]
    if use_regional:
        model = regional.to_keras(regional_model)
        first = regional_data["selection"]["samples"][0]
        prepared["example"] = np.asarray([first.inputs], dtype="float32")
        metadata.update(
            model_type=regional.MODEL_TYPE,
            selected_candidate=regional.MODEL_TYPE,
            residual_alpha=None,
        )
    metadata["diagnosis"] = diagnosis.fit(
        rows,
        # 기본 모델이 쓰는 것과 같은 지점의 예보로 예보 오차를 판단한다.
        fallback.FallbackModel.from_metadata(
            {
                "fallback": fallback_metadata
                if use_regional
                else _train_fallback(rows, version=2)
            }
        ),
        "2023-01-01",
        "2024-01-01",
        capacity.configured(),
    )
    if use_regional and day_ahead is not None:
        metadata["diagnosis"] = (
            diagnosis.fit(
                rows,
                regional_model,
                "2023-01-01",
                "2025-01-01",
                capacity.configured(),
                limit_start="2024-01-01",
                lookup=weather.lookup_day_ahead,
            )
            or metadata["diagnosis"]
        )
    metadata["architecture"] = model.name
    metadata["selection_start"] = selection["timestamps"][0]
    metadata["selection_end"] = selection["timestamps"][-1]
    metadata["scaler_fit_end"] = max(
        r["timestamp"] for r in rows if r["timestamp"] < "2023-01-01"
    )
    metadata["gate_passed"] = promoted
    return model, prepared, metadata, promoted


def train_local(csv_path=None, epochs=BASE_EPOCHS, directory=None) -> dict:
    if csv_path is None:
        from data.storage import latest_upload

        csv_path = latest_upload()
    model, prepared, metadata, passed = _train(load_rows(csv_path), epochs)
    metadata["version"] = "solar-local"
    metadata = save_bundle(
        model, prepared["scaler"], metadata, directory or MODEL_DIR / "solar-daily"
    )
    return {
        "metrics": metadata["metrics"],
        "promoted": False,
        "gate_passed": passed,
        "version": metadata["version"],
        "metadata": metadata,
    }


def _log_and_register(
    model, scaler, metadata, passed, example, model_name=MODEL_NAME, *, promote=True
) -> dict:
    import mlflow
    import mlflow.tensorflow
    from mlflow.tracking import MlflowClient

    from serving_app.tracking import configure_experiment

    configure_experiment()
    with mlflow.start_run(run_name=f"solar-{metadata['mode']}") as run:
        mlflow.log_params(
            {key: metadata[key] for key in ("epochs", "seed", "seq_len", "mode")}
        )
        for key in (
            "selected_candidate",
            "residual_alpha",
            "validation_start",
            "validation_end",
            "parent_version",
        ):
            if metadata.get(key) is not None:
                mlflow.log_param(key, metadata[key])
        for name, scores in metadata.get("selection_candidates", {}).items():
            mlflow.log_metric(f"selection_{name}_rmse", scores["rmse"])
        mlflow.set_tags(
            {
                "simulation": str(metadata.get("simulation", False)).lower(),
                "target_model": model_name,
                "wape_evaluated": str(
                    "wape_pct" in metadata["metrics"]["validation"]["model"]
                ).lower(),
            }
        )
        for split, methods in metadata["metrics"].items():
            for method, scores in methods.items():
                for metric, value in scores.items():
                    if metric == "monthly":
                        for month, monthly_scores in value.items():
                            for key, number in monthly_scores.items():
                                if number is not None:
                                    mlflow.log_metric(
                                        f"{split}_{method}_{month}_{key}", number
                                    )
                    elif value is not None:
                        mlflow.log_metric(f"{split}_{method}_{metric}", value)
        mlflow.log_metric("rmse", metadata["metrics"]["validation"]["model"]["rmse"])
        mlflow.log_metric("error_threshold_mwh", metadata["error_threshold_mwh"])
        if metadata.get("drift_threshold_wape_pct") is not None:
            mlflow.log_metric(
                "drift_threshold_wape_pct", metadata["drift_threshold_wape_pct"]
            )
        mlflow.tensorflow.log_model(
            model,
            name="model",
            input_example=example,
            pip_requirements=str(PROJECT_ROOT / "requirements.txt"),
        )
        with tempfile.TemporaryDirectory() as temp:
            save_bundle(model, scaler, metadata, Path(temp))
            mlflow.log_artifacts(temp, "bundle")
        result = {
            "run_id": run.info.run_id,
            "metrics": metadata["metrics"],
            "rmse": metadata["metrics"]["validation"]["model"]["rmse"],
            "promoted": False,
            "gate_passed": bool(passed),
            "version": None,
            "validation_start": metadata.get("validation_start"),
            "validation_end": metadata.get("validation_end"),
            "parent_version": metadata.get("parent_version"),
        }
        if "selected_candidate" in metadata:
            result["selected_candidate"] = metadata["selected_candidate"]
        if passed:
            version = mlflow.register_model(
                f"runs:/{run.info.run_id}/model", model_name
            )
            if promote:
                registry.set_production(MlflowClient(), model_name, version.version)
            result.update(promoted=promote, version=str(version.version))
        return result


def train_and_register(
    csv_path: str | None = None,
    rows: list[dict] | None = None,
    epochs: int | None = None,
    *,
    promote: bool = True,
) -> dict:
    if rows is None:
        if csv_path is None:
            from data.storage import latest_upload

            csv_path = latest_upload()
        rows = load_rows(csv_path)
    model, prepared, metadata, passed = _train(
        rows, BASE_EPOCHS if epochs is None else epochs
    )
    return _log_and_register(
        model,
        prepared["scaler"],
        metadata,
        passed,
        prepared.get("example", prepared["train"]["X"][:1]),
        promote=promote,
    )


def _refit_regional(
    rows, end, *, incumbent, model_name, metadata_extra, promote
) -> dict:
    """지역 모델을 최근 자료로 다시 적합한다. 연속 관측이 없어도 할 수 있다."""
    current = fallback.FallbackModel.from_metadata(incumbent.metadata)
    data = regional.with_baselines(
        fallback.samples(rows, current.reference, current.version, current.scope), rows
    )
    oldest = (end - timedelta(days=VALIDATION_SPAN_DAYS - 1)).isoformat()
    gate = [stamp for stamp in data["timestamps"] if stamp >= oldest][-VALIDATION_SIZE:]
    if len(gate) < VALIDATION_SIZE:
        raise ValueError(
            f"재학습 검증에는 최근 {VALIDATION_SPAN_DAYS}일 안의 예보가 있는 "
            f"정답 {VALIDATION_SIZE}건이 필요합니다(현재 {len(gate)}건)"
        )
    cutoff = gate[0]
    if cutoff <= max(
        incumbent.metadata.get("training_end", ""),
        incumbent.metadata.get("validation_end", ""),
    ):
        raise ValueError("재학습 검증 구간은 기존 모델 학습·검증 종료 이후여야 합니다")
    selection_cutoff = (parse_timestamp(cutoff) - timedelta(days=28)).isoformat()
    train = regional.part(data, lambda stamp: stamp < selection_cutoff)
    selection = regional.part(data, lambda stamp: selection_cutoff <= stamp < cutoff)
    validation = regional.part(data, lambda stamp: stamp >= cutoff)
    if len(train["y"]) < regional.MIN_TRAINING_SAMPLES or not selection["y"]:
        raise ValueError("재학습에는 검증 이전의 학습 구간과 선택 구간이 필요합니다")
    candidate = fallback.fit(
        train["samples"],
        selection["samples"],
        current.reference,
        current.version,
        current.scope,
    )
    scores = _evaluate_regional(candidate, validation)
    scores["incumbent"] = _evaluate_regional(current, validation)["model"]
    passed = passes_gate(
        scores["model"]["rmse"],
        {k: scores[k]["rmse"] for k in ("persistence", "weekly_mean")},
        scores["incumbent"]["rmse"],
    )
    threshold = incumbent.metadata.get("drift_threshold_wape_pct")
    exported = regional.to_keras(candidate)
    metadata = _metadata(
        train,
        validation,
        {"validation": scores},
        0,
        "fine-tune",
        threshold,
        incumbent.scaler,
    )
    metadata.update(
        model_type=regional.MODEL_TYPE,
        selected_candidate=regional.MODEL_TYPE,
        architecture=exported.name,
        selection_start=selection["timestamps"][0],
        selection_end=selection["timestamps"][-1],
        parent_version=incumbent.registry_version or incumbent.version,
        gate_passed=passed,
        selection_candidates={
            regional.MODEL_TYPE: _evaluate_regional(candidate, selection)["model"]
        },
        fallback=_fallback_metadata(candidate, threshold, validation["samples"]),
        diagnosis=incumbent.metadata.get("diagnosis"),
    )
    metadata.update(metadata_extra or {})
    return _log_and_register(
        exported,
        incumbent.scaler,
        metadata,
        passed,
        np.asarray([train["samples"][0].inputs], dtype="float32"),
        model_name=model_name,
        promote=promote,
    )


def fine_tune(
    rows: list[dict],
    epochs: int = FINE_TUNE_EPOCHS,
    *,
    incumbent=None,
    model_name=MODEL_NAME,
    metadata_extra=None,
    promote=True,
) -> dict:
    """최근 365일에서 마지막 정답 14건은 최종 게이트, 그 앞 28일은 선택에 쓴다."""
    from tensorflow import keras

    from serving_app.model_loader import get_model

    ordered = sorted(rows, key=lambda r: r["timestamp"])
    if len(ordered) < 90:
        raise ValueError("재학습에는 최소 90일의 과거 관측치가 필요합니다")
    end = datetime.fromisoformat(ordered[-1]["timestamp"])
    if end + timedelta(days=1) > datetime.now(ZoneInfo("Asia/Seoul")).replace(
        tzinfo=None
    ):
        raise ValueError("미래 시각의 관측치로 재학습할 수 없습니다")
    earliest = (end - timedelta(days=365) + timedelta(days=1)).isoformat()
    ordered = [row for row in ordered if row["timestamp"] >= earliest]
    incumbent = incumbent if incumbent is not None else get_model()
    if regional.is_regional(incumbent.metadata):
        return _refit_regional(
            ordered,
            end,
            incumbent=incumbent,
            model_name=model_name,
            metadata_extra=metadata_extra,
            promote=promote,
        )
    windows = [
        (w, t)
        for w, t in sample_windows(ordered)
        if not incumbent.scaler.uses_forecast or weather.lookup(t["timestamp"])
    ]
    # 결측을 건너뛴 가장 최근 정답 14건으로 검증하고, 그 앞 28일로 후보를 고른다.
    oldest = (end - timedelta(days=VALIDATION_SPAN_DAYS - 1)).isoformat()
    gate = [(w, t) for w, t in windows if t["timestamp"] >= oldest][-VALIDATION_SIZE:]
    if len(gate) < VALIDATION_SIZE:
        raise ValueError(
            f"재학습 검증에는 최근 {VALIDATION_SPAN_DAYS}일 안에 완전한 입력을 가진 "
            f"정답 {VALIDATION_SIZE}건이 필요합니다(현재 {len(gate)}건)"
        )
    cutoff = gate[0][1]["timestamp"]
    selection_cutoff = (parse_timestamp(cutoff) - timedelta(days=28)).isoformat()
    train = _partition(
        [(w, t) for w, t in windows if t["timestamp"] < selection_cutoff],
        incumbent.scaler,
    )
    selection = _partition(
        [(w, t) for w, t in windows if selection_cutoff <= t["timestamp"] < cutoff],
        incumbent.scaler,
    )
    validation = _partition(gate, incumbent.scaler)
    if not len(train["y"]) or not len(selection["y"]):
        raise ValueError("재학습에는 검증 이전의 학습 구간과 선택 구간이 필요합니다")
    selection_end = max(
        incumbent.metadata.get("training_end", ""),
        incumbent.metadata.get("validation_end", ""),
    )
    if cutoff <= selection_end:
        raise ValueError("재학습 검증 구간은 기존 모델 학습·검증 종료 이후여야 합니다")
    keras.utils.set_random_seed(SEED)
    model = keras.models.clone_model(incumbent._keras_model)
    model.set_weights(incumbent._keras_model.get_weights())
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR), loss="mse"
    )
    _fit(model, incumbent.scaler, train, selection, epochs)
    model, selected_candidate, selected_alpha, selection_candidates = (
        select_daily_candidate(model, incumbent.scaler, train, selection)
    )
    scores = _evaluate(model, validation, incumbent.scaler)
    scores["incumbent"] = _evaluate(
        incumbent._keras_model, validation, incumbent.scaler
    )["model"]
    passed = passes_gate(
        scores["model"]["rmse"],
        {k: scores[k]["rmse"] for k in ("persistence", "weekly_mean")},
        scores["incumbent"]["rmse"],
    )
    # 42일로 다시 정하면 한 계절에 치우치므로 1년치로 정한 기준을 이어받는다.
    wape_threshold = incumbent.metadata.get("drift_threshold_wape_pct")
    if wape_threshold is None:
        wape_threshold = _wape_threshold(model, incumbent.scaler, selection, validation)
    metadata = _metadata(
        train,
        validation,
        {"validation": scores},
        epochs,
        "fine-tune",
        wape_threshold,
        incumbent.scaler,
    )
    metadata.update(
        scaler_fit_end=incumbent.metadata.get("scaler_fit_end"),
        architecture=model.name,
        selection_start=selection["timestamps"][0],
        selection_end=selection["timestamps"][-1],
        parent_version=incumbent.registry_version or incumbent.version,
        gate_passed=passed,
        selected_candidate=selected_candidate,
        residual_alpha=selected_alpha,
        selection_candidates=selection_candidates,
        candidate_selection_rule="minimum selection RMSE; final gate excluded",
        fallback=_refit_fallback(ordered, incumbent, selection_cutoff, cutoff),
        # 원래 발전 수준과 계속 비교할 수 있도록 진단 기준은 다시 적합하지 않는다.
        diagnosis=incumbent.metadata.get("diagnosis"),
    )
    metadata.update(metadata_extra or {})
    return _log_and_register(
        model,
        incumbent.scaler,
        metadata,
        passed,
        train["X"][:1],
        model_name=model_name,
        promote=promote,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="생략하면 최신 업로드 또는 제주 샘플 사용")
    parser.add_argument("--epochs", type=int, default=BASE_EPOCHS)
    args = parser.parse_args()
    print(
        json.dumps(
            train_and_register(args.csv, epochs=args.epochs),
            ensure_ascii=False,
            indent=2,
        )
    )
