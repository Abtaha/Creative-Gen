"""Render and assemble a three-shot sphere film from one persistent world."""

import argparse
import subprocess
from pathlib import Path


def make_teaser(output: Path, scale: float, intervals=((13, 18), (27, 30))) -> None:
    first, last = (
        f"trim=start={start * scale}:end={end * scale},setpts=PTS-STARTPTS"
        for start, end in intervals
    )
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(output / "stations.mp4"),
        "-filter_complex", f"[0:v]split=2[x][y];[x]{first}[a];[y]{last}[b];[a][b]concat=n=2:v=1:a=0[out]",
        "-map", "[out]", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "19",
        "-movflags", "+faststart", str(output / "teaser.mp4"),
    ], check=True)


def main(args):
    renderer = Path(__file__).with_name("blender_spheres.py")
    args.output.mkdir(parents=True, exist_ok=True)
    shots = (
        ("01-platform", 18, "--preset", "infrastructure", "--end-fraction", "0.72", "--roll", "1.5"),
        ("02-emergence", 7, "--preset", "memory", "--end-fraction", "0.72", "--growth"),
        ("03-exterior", 7, "--preset", "archive", "--shot", "orbit"),
    )
    if args.cut == "color-study":
        shots = (
            ("01-platform", 6, "--preset", "sodium", "--end-fraction", "0.09", "--vertical-shift", "-0.13"),
            ("02-colonnade", 5, "--preset", "sodium", "--start-fraction", "0.16",
             "--end-fraction", "0.47", "--vertical-shift", "-0.06", "--roll", "2"),
            ("03-glaze", 4, "--preset", "glaze", "--shot", "detail", "--start-fraction", "0.28",
             "--end-fraction", "0.73"),
            ("04-exterior", 7, "--preset", "afterimage", "--shot", "orbit",
             "--start-fraction", "0.24", "--end-fraction", "0.87"),
        )
    height = ["--height", str(round(args.width * 9 / 32) * 2)] if args.cut == "color-study" else []
    clips = []
    for name, duration, *options in shots:
        output = args.output / name
        samples = max(10, args.samples) if name == "03-glaze" else args.samples
        interpreter = (
            [args.blender, "-b", "--python", str(renderer), "--"]
            if args.blender else [args.python, str(renderer)]
        )
        subprocess.run([
            *interpreter, "--world", str(args.world), "--output", str(output),
            "--seconds", str(duration * args.duration_scale), "--fps", str(args.fps),
            "--width", str(args.width), *height, "--samples", str(samples),
            "--points", str(args.points), "--sphere-scale", "0.86",
            "--subdivisions", "2", *options, *(["--metal"] if args.metal else []),
        ], check=True)
        clips.append(f"{name}/film.mp4")
    playlist = args.output / "shots.txt"
    playlist.write_text("".join(f"file '{clip}'\n" for clip in clips))
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
        "-i", str(playlist), "-c", "copy", "-movflags", "+faststart", str(args.output / "stations.mp4"),
    ], check=True)
    intervals = ((9, 14), (17, 20)) if args.cut == "color-study" else ((13, 18), (27, 30))
    make_teaser(args.output, args.duration_scale, intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    tools = parser.add_mutually_exclusive_group(required=True)
    tools.add_argument("--python", help="Python interpreter with Blender's bpy installed.")
    tools.add_argument("--blender", help="Blender executable.")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--points", type=int, default=72000)
    parser.add_argument("--duration-scale", type=float, default=1.0)
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--cut", choices=("original", "color-study"), default="original")
    main(parser.parse_args())
