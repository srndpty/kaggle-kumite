"""Run isolated, non-publishing GPU feasibility checks before E00."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from assets import fold_targets, load_active, partition_ids, registration
from detector import Letterbox, capture_roi_before_nms, model_at, require_finite
from torch.utils.data import DataLoader
from training_data import Radiographs, collate


def run(annotations: Path, split: Path, archive: Path, weights: Path) -> list[dict[str, object]]:
    if not torch.cuda.is_available():
        raise RuntimeError("production preflight requires CUDA")
    bundle, raw = load_active(annotations, split, registration())
    fit_ids, assessment_ids = partition_ids(bundle, "0")
    truth, _ = fold_targets(bundle, raw, "0", merge_training=False)
    amended = [
        dict(row, class_id="14") if row["image_id"] in assessment_ids else row for row in raw
    ]
    if fold_targets(bundle, amended, "0", merge_training=False)[0] != truth:
        raise ValueError("external assessment labels changed training targets")
    normals = sorted(truth[14])[:8]
    findings = sorted({key for label in range(14) for key in truth[label]})[:8]
    ids = [key for pair in zip(normals, findings, strict=True) for key in pair]
    if len(ids) != 16 or set(ids) - fit_ids:
        raise ValueError("smoke set must contain both kinds of training-only example")
    scoped = {
        label: {key: boxes for key, boxes in truth[label].items() if key in ids}
        for label in range(15)
    }
    timing_ids = sorted(fit_ids)[200:296]
    measurements: list[dict[str, object]] = []
    for size in (640, 800):
        torch.manual_seed(75)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        device = torch.device("cuda")
        model = model_at(size, weights, device)
        optimizer = torch.optim.SGD(
            [value for value in model.parameters() if value.requires_grad],
            lr=0.005 * (0.001 + 0.999 / 500),
            momentum=0.9,
            weight_decay=0.0005,
        )
        dataset = Radiographs(archive, bundle["images"], ids, scoped, size, training=True)
        loader = DataLoader(
            dataset, batch_size=4, num_workers=4, collate_fn=collate, pin_memory=True
        )
        waits, steps, losses = [], [], []
        empty = positive = 0
        before = time.perf_counter()
        images = []
        targets = []
        terms = {}
        loss = torch.zeros((), device=device)
        for batch in loader:
            waits.append(time.perf_counter() - before)
            images = [item[1].to(device) for item in batch]
            targets = [{key: value.to(device) for key, value in item[2].items()} for item in batch]
            for key, _, target, geometry in batch:
                boxes = [box for label in range(14) for box in scoped[label].get(key, [])]
                empty += not boxes
                positive += bool(boxes)
                for flip in (False, True):
                    transform = Letterbox(geometry.width, geometry.height, size, flip)
                    projected = torch.tensor([transform.project(box) for box in boxes]).reshape(
                        -1, 4
                    )
                    if not torch.allclose(
                        transform.original(projected),
                        torch.tensor(boxes).reshape(-1, 4),
                        atol=0.002,
                        rtol=0,
                    ):
                        raise ValueError("letterbox/pad/flip did not round-trip original boxes")
                if len(target["boxes"]) != len(boxes):
                    raise ValueError("training targets are incomplete")
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            terms = model(images, targets)
            require_finite("loss component", list(terms.values()))
            loss = sum(terms.values(), torch.zeros((), device=device))
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            steps.append(time.perf_counter() - start)
            losses.append(float(loss.detach()))
            before = time.perf_counter()
        model.eval()
        capture_roi_before_nms(model)
        with torch.inference_mode():
            prediction = model(images[:1])[0]
            require_finite("pre-NMS smoke candidates", list(prediction.values()))
        timing_set = Radiographs(
            archive, bundle["images"], timing_ids, {label: {} for label in range(15)}, size
        )
        timing = iter(DataLoader(timing_set, batch_size=4, num_workers=8, collate_fn=collate))
        first = time.perf_counter()
        next(timing)
        warm = time.perf_counter()
        timing_count = sum(len(batch) for batch in timing)
        timing_end = time.perf_counter()
        measurements.append(
            {
                "resolution": size,
                "gpu": torch.cuda.get_device_name(),
                "batch": 4,
                "steps": len(steps),
                "gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "loader_wait_s": waits,
                "decode_throughput_8_workers_images_s": timing_count / (timing_end - warm),
                "decode_loader_startup_seconds": warm - first,
                "decode_timing_images": timing_count + 4,
                "loader_effective_images_s": len(ids) / sum(waits),
                "loader_steady_images_s": 12 / sum(waits[1:]),
                "step_median_s": statistics.median(steps),
                "step_seconds": steps,
                "losses": losses,
                "empty": empty,
                "positive": positive,
                "roi_pre_nms_candidates": len(prediction["boxes"]),
            }
        )
        print(json.dumps(measurements[-1], allow_nan=False), flush=True)
        del optimizer, model, images, targets, terms, loss, prediction
    return measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations", "split", "archive", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(args.annotations, args.split, args.archive, args.weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
