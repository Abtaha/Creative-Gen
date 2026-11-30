"""Build submission figures and Markdown tables from measured experiment outputs."""

import argparse
import csv
import json
import statistics
import subprocess
from functools import partial
from pathlib import Path

from PIL import Image

from novel_view import rasterize
from phase3 import contact_sheet
from phase4 import load_reference
from scene import PersistentScene
from trajectory import Motion


figure = partial(contact_sheet, tile=384)


def data(path):
    return json.loads(path.read_text())


def write_report(root, output, table):
    with (root / "phase3/metrics.csv").open(newline="") as file:
        cases = list(csv.DictReader(file))
    phase4 = data(root / "phase4/metrics.json")
    worlds = {
        name: (data(root / f"{name}/summary.json"), data(root / f"{name}/state.json"))
        for name in ("world-minimal", "world-full", "semantic-abrupt", "semantic-linear",
                     "semantic-smoothstep", "world-no-expansion")
    }
    fixed_long = root / "world-full-constant"
    if (fixed_long / "summary.json").exists():
        worlds["world-full-constant"] = (
            data(fixed_long / "summary.json"), data(fixed_long / "state.json"),
        )
    ablation = data(root / "ablation-independent/metrics.json")
    output.mkdir(parents=True, exist_ok=True)
    station = root / "station-cuda"
    completed = root / "phase3/translated_yaw_1024"
    fused = root / "phase4/translated_yaw_1024"
    figure(output / "phase2_views.jpg", [
        [(f"{pose} / reprojection", root / f"phase2/{pose}/rgb.png"),
         ("Raw coverage", root / f"phase2/{pose}/raw_coverage.png"),
         ("Coverage overlay", root / f"phase2/{pose}/overlay.png")]
        for pose in ("original", "forward_2m", "forward_4m", "yaw_right_5deg")
    ])
    import torch

    initial, camera = load_reference(station, torch.device("cpu"))
    detached_view = rasterize(initial.cloud, Motion(forward=-1.5, lateral=-4.0, yaw=21).apply(camera))
    cloud_image = output / "initial_cloud.png"
    Image.fromarray(detached_view.rgb.numpy()).save(cloud_image)

    _, growth = worlds["world-full"]
    folders = [root / "world-full" / f for f in growth["checkpoints"]]
    if not folders:
        raise ValueError("The full run must contain at least one accepted checkpoint.")
    last = folders[-1]
    chosen = [folders[i] for i in sorted({min(i, len(folders) - 1) for i in (0, 2, 5, len(folders) - 1)})]
    figure(output / "pipeline.jpg", [
        [("Initial SDXL RGB", station / "rgb.png"), ("Initial cloud seen off-axis", cloud_image),
         ("Target reprojection", completed / "reprojected.png")],
        [("Initial estimated axial depth", depth_image(station / "depth.npy", output / "initial_depth.png")),
         ("Generation mask", completed / "generation_mask.png"),
         ("Masked SDXL completion", completed / "final.png")],
        [("Aligned estimated depth", fused / "aligned.png"), ("Accepted 3D samples", fused / "accepted.png"),
         ("Fused target rerender", fused / "target_after/rgb.png")],
    ])
    figure(output / "growth.jpg", [[
        (f"Keyframe {data(folder / 'keyframe.json')['keyframe']}", folder / "after/rgb.png")
        for folder in chosen
    ]])
    if "world-full-constant" in worlds:
        figure(output / "long_worlds.jpg", [
            [
                (f"{label} · stage {i + 1}",
                 root / name / worlds[name][1]["checkpoints"][i] / "after/rgb.png")
                for i in sorted({0, len(worlds[name][1]["checkpoints"]) // 2,
                                 len(worlds[name][1]["checkpoints"]) - 1})
            ]
            for name, label in (("world-full-constant", "Fixed prompt"), ("world-full", "Smoothstep"))
            if worlds[name][1]["checkpoints"]
        ])
    figure(output / "semantic.jpg", [
        [(f"{display} · {data(root / name / folder / 'keyframe.json')['distance']:.2f} m",
          root / name / folder / "completed.png") for folder in worlds[name][1]["checkpoints"]]
        for name, display in (
            ("world-minimal", "Constant"), ("semantic-abrupt", "Abrupt"),
            ("semantic-linear", "Linear"), ("semantic-smoothstep", "Smoothstep"),
        )
    ])
    alternates = {name: data(root / name / "state.json") for name in ("sequence-B", "sequence-C")
                  if (root / name / "state.json").exists()}
    if alternates:
        figure(output / "alternate_sequences.jpg", [
            [(f"{name} · {data(root / name / folder / 'keyframe.json')['distance']:.2f} m",
              root / name / folder / "completed.png") for folder in state["checkpoints"]]
            for name, state in alternates.items()
        ])
    key = root / "world-minimal" / worlds["world-minimal"][1]["checkpoints"][-1]
    paired_state = worlds["world-minimal"][1]["trajectory"][-1]
    paired_camera = Motion(**paired_state["motion"]).apply(camera)
    paired_scene = PersistentScene.load(root / "world-minimal/final.npz", torch.device("cpu"))
    paired_before = float(rasterize(initial.cloud, paired_camera).unknown.float().mean())
    paired_after = float(rasterize(paired_scene.cloud, paired_camera).unknown.float().mean())
    figure(output / "sphere_ablation.jpg", [[
        ("Ordinary z-buffer point rendering", key / "after/rgb.png"),
        ("Uniform 55k spheres", root / "spheres-uniform/frames/00001.png"),
        ("Provenance-aware 55k spheres", root / "benchmark-55000/frames/00001.png"),
    ]])
    figure(output / "independent_ablation.jpg", [[
        ("Target projection", completed / "reprojected.png"),
        ("Independent same-seed SDXL", root / "ablation-independent/independent.png"),
        ("Geometry-conditioned SDXL", completed / "final.png"),
    ]])
    figure(output / "alignment_ablation.jpg", [
        [(f"{row['case']} · raw estimate", root / "phase4" / row["case"] / "predicted.png"),
         ("Aligned depth", root / "phase4" / row["case"] / "aligned.png"),
         ("Direct overlap residual", root / "phase4" / row["case"] / "residual.png")]
        for row in phase4
    ])
    figure(output / "failures.jpg", [[
        ("Sparse forward +4 m", root / "phase2/forward_4m/overlay.png"),
        ("512px lighting mismatch", root / "phase3/translated_yaw_512/final.png"),
        ("Late depth residuals", last / "residual.png"),
        ("Late geometry fragments", last / "after/rgb.png"),
    ]])
    artworks = [
        (name.title(), root / f"still-{name}" / "frames/00001.png")
        for name in ("archive", "porcelain", "memory")
        if (root / f"still-{name}" / "frames/00001.png").exists()
    ]
    orbit = root / "final-film/03-exterior/frames/00046.png"
    if orbit.exists():
        artworks.append(("Exterior orbit", orbit))
    if artworks:
        figure(output / "artwork.jpg", [artworks])

    lines = [
        "# Measured results", "",
        "All results below are read from saved artifacts. Depth errors are in meters against the previous estimated reconstruction.", "",
        "## Novel views and masked completion", "",
        "| Pose | Direct coverage | Visibility after splats |",
        "| --- | ---: | ---: |",
    ]
    with (root / "phase2/coverage.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            lines.append(f"| {row['pose']} | {float(row['raw_fraction']):.2%} | {float(row['visible_fraction']):.2%} |")
    seconds = [float(row["inference_seconds"]) for row in cases]
    memory = max(float(row["peak_cuda_gib"]) for row in cases)
    max_error = max(int(row["direct_max_error_u8"]) for row in cases)
    exact = (completed / "final.png").read_bytes() == (root / "phase3/repeat_seed_42/final.png").read_bytes()
    lines.extend([
        "", f"The masked sweep ran {len(cases)} cases with seeds 7, 42 and 123. "
        f"Completion time ranged from {min(seconds):.2f} to {max(seconds):.2f} s and peaked at {memory:.2f} GiB allocated. "
        f"Maximum direct-pixel error was {max_error}/255. The repeated seed {'matched byte-for-byte' if exact else 'produced a different file'}.",
        "", "## One-step alignment and fusion", "",
        "| Pose | Alignment | Raw metric held-out MAE | Selected held-out MAE | Added / rejected | Unknown before → after | Original-view depth MAE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in phase4:
        fit = row["alignment"]["selected"]
        raw = row["alignment"]["fits"][0]
        count, target = row["counts"], row["target"]
        lines.append(
            f"| {row['case']} | {fit['method']} | {raw['heldout_mae']:.3f} | {fit['heldout_mae']:.3f} | "
            f"{count['accepted']:,} / {count['rejected']:,} | {target['before_unknown']:.2%} → {target['after_unknown']:.2%} | "
            f"{row['source']['previous_depth_mae']:.3f} |"
        )
    lines.extend([
        "", "The middle viewpoint is held out from the visibility checks. Its maximum change on overlap was "
        f"{max(row['middle']['previous_depth_max'] for row in phase4):.3f} m across the three cases, "
        "despite sub-millimeter mean differences. Voxel deduplication limits coverage gain in sparse views.",
        "", "## Recursive generation and semantic ablation", "",
        "| Run | Accepted keyframes | Points | Distance (m) | Median held-out MAE (m) | Median inference (s) | Peak allocation (GiB) | Rejected expansions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, (summary, state) in worlds.items():
        accepted = [e for e in state["events"] if e["status"] == "accepted"]
        median = lambda key: statistics.median(key(e) for e in accepted)
        metrics = (f"{median(lambda e: e['alignment']['selected']['heldout_mae']):.3f} | "
                   f"{median(lambda e: e['seconds']):.2f} | {max(e['peak_cuda_gib'] for e in accepted):.2f}") if accepted else "— | — | —"
        lines.append(f"| {name} | {summary['keyframes']} | {summary['points']:,} | {summary['distance']:.2f} | {metrics} | {summary['rejected']} |")
    accepted = [e for e in growth["events"] if e["status"] == "accepted"]
    overlap_retries = sum(event["status"] == "insufficient_overlap" for event in growth["events"])
    lines.extend([
        "", f"The full run used {len(accepted)} accepted seed draws: "
        + ", ".join(str(e["seed"]) for e in accepted) + ". "
        f"It retained exact source-camera RGB and depth, and peak overlap MAE on accepted keyframes reached "
        f"{max(e['alignment']['selected']['heldout_mae'] for e in accepted):.3f} m.",
        f"The planner also shortened or skipped {overlap_retries} proposals because overlap was insufficient.",
        "", f"At the matched terminal pose, the initial cloud left {paired_before:.2%} unknown and the "
        f"three-keyframe fused cloud left {paired_after:.2%} unknown.",
        "", "Under the identical first three planned poses and seed schedule, the four semantic runs each accepted three frames. "
        "Once a completion is fused, subsequent renders have different prior geometry and masks. The montage is a qualitative comparison of the resulting worlds.",
        "Linear and smoothstep conditions introduced ribbing in the first new edge and revealed taller Gothic windows in later views. "
        "Abrupt conditioning introduced Gothic forms later. The small comparison does not establish a smoothstep advantage over linear blending. "
        "The longer run shows a visually identifiable warehouse-like truss area alongside cracks and clipped surfaces.",
        "", "## Independent generation and render ablations", "",
        f"The independent full-mask SDXL control used seed {ablation['matched_seed']} and {ablation['matched_steps']} steps. "
        f"Direct-pixel absolute RGB error was {ablation['independent']['direct_mae_u8']:.2f}/255 "
        f"for the independent control and {ablation['masked']['direct_mae_u8']:.2f}/255 for masked completion.",
        "", "The ordinary-point, uniform-sphere, and provenance-aware renders use the same terminal view from the minimal run. "
        "The two sphere renders use the same 55,000 sampled points and lighting.",
        "", "## Figure and video files", "",
        "The figures are generated by `report_assets.py` from `outputs/`. The full render uses the final full-run NPZ and the poses in `state.json`.",
    ])
    benchmarks = [data(root / f"benchmark-{count}/render.json") for count in (25000, 55000, 90000)
                  if (root / f"benchmark-{count}/render.json").exists()]
    if benchmarks:
        lines.extend(["", "Single-frame CPU Cycles benchmarks used the same 384-pixel camera and four samples."])
        for run in benchmarks:
            lines.append(f"- {run['sphere_count']:,} spheres rendered in {run['seconds']:.2f} s after setup.")
    if alternates:
        lines.extend(["", "The alternate sequence smoke runs each used the three-keyframe schedule. "
                      "Their progression covers the first transition and only part of the second. "
                      "Sequence B introduced reflective flooring and tall glazing. Sequence C introduced "
                      "industrial bays, with no clear organic architecture at the sampled distances."])
        for name, state in alternates.items():
            lines.append(f"- {name} accepted {len(state['checkpoints'])} checkpoints.")
    film = root / "final-film/stations.mp4"
    if film.exists():
        probe = data_from_video(film)
        lines.extend(["", f"The final master contains {probe['nb_frames']} frames at "
                      f"{probe['width']} × {probe['height']} pixels and runs "
                      f"{float(probe['duration']):.1f} seconds."])
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")


def data_from_video(path: Path) -> dict:
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,duration,nb_frames", "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)["streams"][0]


def depth_image(path, target):
    import numpy as np

    values = np.load(path, allow_pickle=False)
    preview = (np.nan_to_num(values).clip(0, 20) * (255 / 20)).astype(np.uint8)
    Image.fromarray(preview).save(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=Path("outputs"), type=Path)
    parser.add_argument("--figures", default=Path("outputs/submission"), type=Path)
    parser.add_argument("--table", default=Path("submission/results.md"), type=Path)
    args = parser.parse_args()
    write_report(args.runs, args.figures, args.table)
