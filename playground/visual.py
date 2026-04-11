import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Arm rollout trace JSON")
    parser.add_argument("--input", type=str, required=True, help="Trace JSON path created by body/arm/train.py --trace-out")
    parser.add_argument("--out", type=str, default="temp/arm_trace.mp4", help="Output path (.mp4 for manim, .png for matplotlib)")
    parser.add_argument("--backend", type=str, default="manim", choices=["manim", "matplotlib"], help="Rendering backend")
    parser.add_argument("--fps", type=int, default=30, help="Playback fps for manim backend")
    parser.add_argument("--quality", type=str, default="l", choices=["l", "m", "h"], help="Manim quality: l=low, m=medium, h=high")
    parser.add_argument("--show", action="store_true", help="Display plot window")
    return parser.parse_args()


def _load_trace(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _summary(series: dict[str, list[float]]) -> str:
    ee = np.asarray(series.get("ee_error", []), dtype=float)
    je = np.asarray(series.get("joint_error", []), dtype=float)
    en = np.asarray(series.get("energy", []), dtype=float)
    if ee.size == 0:
        return "No trace samples"
    return (
        f"ee_err mean={ee.mean():.4f}, min={ee.min():.4f}, last={ee[-1]:.4f} | "
        f"joint_err mean={je.mean():.4f} | energy mean={en.mean():.4f}"
    )


def _render_matplotlib(trace: dict, out_path: Path, show: bool) -> None:
    meta = trace.get("meta", {})
    series = trace.get("series", {})

    step = np.asarray(series.get("step", []), dtype=float)
    shoulder = np.asarray(series.get("shoulder", []), dtype=float)
    shoulder_ref = np.asarray(series.get("shoulder_ref", []), dtype=float)
    elbow = np.asarray(series.get("elbow", []), dtype=float)
    elbow_ref = np.asarray(series.get("elbow_ref", []), dtype=float)
    ee_error = np.asarray(series.get("ee_error", []), dtype=float)
    joint_error = np.asarray(series.get("joint_error", []), dtype=float)
    energy = np.asarray(series.get("energy", []), dtype=float)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for plotting. Install it with: pip install matplotlib"
        ) from exc

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(step, shoulder, label="shoulder", linewidth=1.6)
    axes[0].plot(step, shoulder_ref, label="shoulder_ref", linestyle="--", linewidth=1.2)
    axes[0].plot(step, elbow, label="elbow", linewidth=1.6)
    axes[0].plot(step, elbow_ref, label="elbow_ref", linestyle="--", linewidth=1.2)
    axes[0].set_ylabel("Joint angle [rad]")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best", fontsize=9)

    axes[1].plot(step, ee_error, label="ee_error", color="#D95F02", linewidth=1.6)
    hold_tol = float(meta.get("hold_tol", 0.0))
    if hold_tol > 0.0:
        axes[1].axhline(hold_tol, color="#1B9E77", linestyle=":", linewidth=1.2, label=f"hold_tol={hold_tol:.3f}")
    axes[1].plot(step, joint_error, label="joint_error", color="#7570B3", linewidth=1.3)
    axes[1].set_ylabel("Error")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best", fontsize=9)

    axes[2].plot(step, energy, label="energy", color="#666666", linewidth=1.4)
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Mean activation")
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="best", fontsize=9)

    env_id = str(meta.get("env_id", "unknown-env"))
    progress = float(meta.get("eval_progress", 0.0))
    fig.suptitle(f"Arm Rollout Trace | env={env_id} | eval_progress={progress:.2f}")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    if show:
        plt.show()


def _render_manim_planar(trace: dict, out_path: Path, fps: int, quality: str) -> None:
    try:
        import manim as mn
    except ImportError as exc:
        raise RuntimeError("manim backend requires manim package") from exc

    series = trace.get("series", {})
    step = np.asarray(series.get("step", []), dtype=float)
    shoulder = np.asarray(series.get("shoulder", []), dtype=float)
    shoulder_ref = np.asarray(series.get("shoulder_ref", []), dtype=float)
    elbow = np.asarray(series.get("elbow", []), dtype=float)
    elbow_ref = np.asarray(series.get("elbow_ref", []), dtype=float)
    ee_error = np.asarray(series.get("ee_error", []), dtype=float)
    energy = np.asarray(series.get("energy", []), dtype=float)

    n = int(step.size)
    y_all = np.concatenate([shoulder, shoulder_ref, elbow, elbow_ref])
    y_min = float(np.min(y_all) - 0.2)
    y_max = float(np.max(y_all) + 0.2)
    y_step = max(0.2, (y_max - y_min) / 5.0)
    max_err = max(1e-6, float(np.max(ee_error)))

    class ArmTraceScene(mn.Scene):
        def construct(self) -> None:
            idx = mn.ValueTracker(0)
            shoulder_origin = np.array([-5.0, 1.5, 0.0])
            upper_len = 1.6
            fore_len = 1.4

            def i() -> int:
                return min(n - 1, max(0, int(idx.get_value())))

            def arm_points() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                k = i()
                sh = float(shoulder[k])
                el = float(elbow[k])
                p0 = shoulder_origin
                p1 = p0 + np.array([upper_len * np.cos(sh), upper_len * np.sin(sh), 0.0])
                p2 = p1 + np.array([fore_len * np.cos(sh + el), fore_len * np.sin(sh + el), 0.0])
                return p0, p1, p2

            shoulder_dot = mn.Dot(shoulder_origin, color=mn.BLUE_E)
            upper_arm = mn.always_redraw(lambda: mn.Line(arm_points()[0], arm_points()[1], color=mn.BLUE, stroke_width=8))
            fore_arm = mn.always_redraw(lambda: mn.Line(arm_points()[1], arm_points()[2], color=mn.RED, stroke_width=8))
            elbow_dot = mn.always_redraw(lambda: mn.Dot(arm_points()[1], color=mn.YELLOW))
            hand_dot = mn.always_redraw(lambda: mn.Dot(arm_points()[2], color=mn.GREEN))

            axes = mn.Axes(
                x_range=[1, n, max(1, n // 8)],
                y_range=[y_min, y_max, y_step],
                x_length=6.2,
                y_length=3.6,
                axis_config={"include_tip": False},
            ).to_edge(mn.RIGHT).shift(mn.DOWN * 0.2)
            axis_labels = axes.get_axis_labels(mn.Text("step", font_size=20), mn.Text("rad", font_size=20))

            g_sh = axes.plot_line_graph(x_values=step.tolist(), y_values=shoulder.tolist(), line_color=mn.BLUE, add_vertex_dots=False)
            g_sh_ref = axes.plot_line_graph(x_values=step.tolist(), y_values=shoulder_ref.tolist(), line_color=mn.BLUE_D, add_vertex_dots=False)
            g_el = axes.plot_line_graph(x_values=step.tolist(), y_values=elbow.tolist(), line_color=mn.RED, add_vertex_dots=False)
            g_el_ref = axes.plot_line_graph(x_values=step.tolist(), y_values=elbow_ref.tolist(), line_color=mn.RED_D, add_vertex_dots=False)

            tracker_line = mn.always_redraw(
                lambda: axes.get_vertical_line(
                    axes.c2p(float(max(1, i() + 1)), y_max),
                    color=mn.YELLOW,
                    line_func=mn.Line,
                )
            )

            info = mn.always_redraw(
                lambda: mn.Text(
                    f"step={i()+1}/{n}  ee={float(ee_error[i()]):.3f}  energy={float(energy[i()]):.3f}",
                    font_size=24,
                ).to_edge(mn.UP)
            )

            err_box = mn.Rectangle(width=2.6, height=0.26, color=mn.WHITE).move_to(np.array([-5.0, -1.8, 0.0]))
            err_fill = mn.always_redraw(
                lambda: mn.Rectangle(
                    width=max(0.04, 2.6 * float(ee_error[i()] / max_err)),
                    height=0.22,
                    color=mn.ORANGE,
                    fill_opacity=0.9,
                ).align_to(err_box, mn.LEFT).move_to(
                    np.array([-5.0 - (2.6 - max(0.04, 2.6 * float(ee_error[i()] / max_err))) / 2.0, -1.8, 0.0])
                )
            )
            err_label = mn.Text("EE error", font_size=20).next_to(err_box, mn.UP, buff=0.1)

            title = mn.Text("Arm Trace (Manim)", font_size=30).to_corner(mn.UL)

            self.play(mn.FadeIn(title), mn.Create(axes), mn.FadeIn(axis_labels), run_time=0.8)
            self.add(shoulder_dot, upper_arm, fore_arm, elbow_dot, hand_dot)
            self.add(g_sh, g_sh_ref, g_el, g_el_ref, tracker_line)
            self.add(err_box, err_fill, err_label, info)
            self.play(idx.animate.set_value(n - 1), run_time=max(4.0, n / float(max(1, fps))), rate_func=mn.linear)

    quality_map = {
        "l": "low_quality",
        "m": "medium_quality",
        "h": "high_quality",
    }

    out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with mn.tempconfig(
        {
            "quality": quality_map[quality],
            "fps": int(max(1, fps)),
            "disable_caching": True,
            "output_file": out_path.stem,
            "media_dir": str(out_path.parent),
            "format": "mp4",
        }
    ):
        scene = ArmTraceScene()
        scene.render()
        rendered = Path(scene.renderer.file_writer.movie_file_path)
        if rendered.resolve() != out_path.resolve():
            shutil.copyfile(rendered, out_path)


def _render_manim_spatial(trace: dict, out_path: Path, fps: int, quality: str) -> None:
    try:
        import manim as mn
    except ImportError as exc:
        raise RuntimeError("manim backend requires manim package") from exc

    series = trace.get("series", {})
    step = np.asarray(series.get("step", []), dtype=float)
    shoulder_yaw = np.asarray(series.get("shoulder_yaw", []), dtype=float)
    shoulder_pitch = np.asarray(series.get("shoulder", []), dtype=float)
    shoulder_roll = np.asarray(series.get("shoulder_roll", []), dtype=float)
    elbow = np.asarray(series.get("elbow", []), dtype=float)
    shoulder_yaw_ref = np.asarray(series.get("shoulder_yaw_ref", []), dtype=float)
    shoulder_pitch_ref = np.asarray(series.get("shoulder_ref", []), dtype=float)
    shoulder_roll_ref = np.asarray(series.get("shoulder_roll_ref", []), dtype=float)
    elbow_ref = np.asarray(series.get("elbow_ref", []), dtype=float)
    ee_error = np.asarray(series.get("ee_error", []), dtype=float)
    energy = np.asarray(series.get("energy", []), dtype=float)

    n = int(step.size)
    if n == 0:
        raise ValueError("Trace is empty")

    l1 = 1.6
    l2 = 1.4
    max_err = max(1e-6, float(np.max(ee_error)))

    def _orthonormal_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        up = np.asarray([0.0, 0.0, 1.0], dtype=float)
        if abs(float(np.dot(up, direction))) > 0.95:
            up = np.asarray([0.0, 1.0, 0.0], dtype=float)
        v = np.cross(up, direction)
        v /= max(1e-9, float(np.linalg.norm(v)))
        w = np.cross(direction, v)
        w /= max(1e-9, float(np.linalg.norm(w)))
        return v, w

    def _fk_3d(yaw: float, pitch: float, roll: float, elbow_angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.asarray(
            [
                np.cos(pitch) * np.cos(yaw),
                np.cos(pitch) * np.sin(yaw),
                np.sin(pitch),
            ],
            dtype=float,
        )
        u /= max(1e-9, float(np.linalg.norm(u)))
        v, w = _orthonormal_basis(u)
        p0 = np.asarray([0.0, 0.0, 0.0], dtype=float)
        p1 = p0 + l1 * u
        bend_dir = np.cos(roll) * w + np.sin(roll) * v
        bend_dir /= max(1e-9, float(np.linalg.norm(bend_dir)))
        fore_dir = np.cos(elbow_angle) * u + np.sin(elbow_angle) * bend_dir
        fore_dir /= max(1e-9, float(np.linalg.norm(fore_dir)))
        p2 = p1 + l2 * fore_dir
        return p0, p1, p2

    class ArmTrace3DScene(mn.ThreeDScene):
        def construct(self) -> None:
            idx = mn.ValueTracker(0)

            def i() -> int:
                return min(n - 1, max(0, int(idx.get_value())))

            def arm_points() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                k = i()
                return _fk_3d(
                    float(shoulder_yaw[k]),
                    float(shoulder_pitch[k]),
                    float(shoulder_roll[k]),
                    float(elbow[k]),
                )

            def arm_points_ref() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                k = i()
                return _fk_3d(
                    float(shoulder_yaw_ref[k]),
                    float(shoulder_pitch_ref[k]),
                    float(shoulder_roll_ref[k]),
                    float(elbow_ref[k]),
                )

            self.set_camera_orientation(phi=68 * mn.DEGREES, theta=-42 * mn.DEGREES, zoom=0.95)

            axes = mn.ThreeDAxes(
                x_range=[-3.4, 3.4, 1.0],
                y_range=[-3.4, 3.4, 1.0],
                z_range=[-2.6, 2.6, 1.0],
                x_length=7.0,
                y_length=7.0,
                z_length=5.4,
            )

            shoulder_dot = mn.Dot3D(point=np.array([0.0, 0.0, 0.0]), color=mn.BLUE_E, radius=0.055)
            upper_arm = mn.always_redraw(lambda: mn.Line(arm_points()[0], arm_points()[1], color=mn.BLUE, stroke_width=8))
            fore_arm = mn.always_redraw(lambda: mn.Line(arm_points()[1], arm_points()[2], color=mn.GREEN, stroke_width=8))
            elbow_dot = mn.always_redraw(lambda: mn.Dot3D(point=arm_points()[1], color=mn.YELLOW, radius=0.05))
            hand_dot = mn.always_redraw(lambda: mn.Dot3D(point=arm_points()[2], color=mn.GREEN_E, radius=0.06))

            upper_arm_ref = mn.always_redraw(lambda: mn.Line(arm_points_ref()[0], arm_points_ref()[1], color=mn.GRAY_B, stroke_width=5))
            fore_arm_ref = mn.always_redraw(lambda: mn.Line(arm_points_ref()[1], arm_points_ref()[2], color=mn.GRAY_C, stroke_width=5))
            hand_ref_dot = mn.always_redraw(lambda: mn.Dot3D(point=arm_points_ref()[2], color=mn.GRAY_C, radius=0.04))

            trail = mn.TracedPath(lambda: hand_dot.get_center(), stroke_color=mn.ORANGE, stroke_width=3)

            title = mn.Text("R^3 space", font_size=34).to_corner(mn.UL)
            info = mn.always_redraw(
                lambda: mn.Text(
                    f"step={i()+1}/{n}  ee={float(ee_error[i()]):.3f}  energy={float(energy[i()]):.3f}",
                    font_size=24,
                ).to_edge(mn.UP)
            )
            err_bar = mn.always_redraw(
                lambda: mn.Rectangle(
                    width=max(0.04, 2.2 * float(ee_error[i()] / max_err)),
                    height=0.16,
                    color=mn.ORANGE,
                    fill_opacity=0.9,
                ).to_corner(mn.DL).shift(mn.RIGHT * 1.3 + mn.UP * 0.5)
            )
            err_box = mn.Rectangle(width=2.2, height=0.16, color=mn.WHITE).to_corner(mn.DL).shift(mn.RIGHT * 1.3 + mn.UP * 0.5)

            self.add_fixed_in_frame_mobjects(title, info, err_box, err_bar)
            self.play(mn.Create(axes), mn.FadeIn(shoulder_dot), run_time=0.9)
            self.add(upper_arm_ref, fore_arm_ref, hand_ref_dot)
            self.add(upper_arm, fore_arm, elbow_dot, hand_dot, trail)
            self.begin_ambient_camera_rotation(rate=0.07)
            self.play(idx.animate.set_value(n - 1), run_time=max(4.0, n / float(max(1, fps))), rate_func=mn.linear)
            self.stop_ambient_camera_rotation()

    quality_map = {
        "l": "low_quality",
        "m": "medium_quality",
        "h": "high_quality",
    }

    out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with mn.tempconfig(
        {
            "quality": quality_map[quality],
            "fps": int(max(1, fps)),
            "disable_caching": True,
            "output_file": out_path.stem,
            "media_dir": str(out_path.parent),
            "format": "mp4",
        }
    ):
        scene = ArmTrace3DScene()
        scene.render()
        rendered = Path(scene.renderer.file_writer.movie_file_path)
        if rendered.resolve() != out_path.resolve():
            shutil.copyfile(rendered, out_path)


def _render_manim(trace: dict, out_path: Path, fps: int, quality: str) -> None:
    series = trace.get("series", {})
    is_spatial = all(
        key in series
        for key in (
            "shoulder_yaw",
            "shoulder",
            "shoulder_roll",
            "elbow",
            "shoulder_yaw_ref",
            "shoulder_ref",
            "shoulder_roll_ref",
            "elbow_ref",
        )
    )
    if is_spatial:
        _render_manim_spatial(trace, out_path=out_path, fps=fps, quality=quality)
    else:
        _render_manim_planar(trace, out_path=out_path, fps=fps, quality=quality)


def main() -> None:
    args = _parse_args()
    trace_path = Path(args.input)
    if not trace_path.exists():
        raise FileNotFoundError(f"Trace file not found: {trace_path}")

    trace = _load_trace(trace_path)
    series = trace.get("series", {})
    step = np.asarray(series.get("step", []), dtype=float)

    if step.size == 0:
        raise ValueError("Trace is empty. Re-run evaluation with --trace-out.")

    out_path = Path(args.out)
    if args.backend == "manim":
        _render_manim(trace, out_path=out_path, fps=args.fps, quality=args.quality)
        out_path = out_path.with_suffix(".mp4")
    else:
        _render_matplotlib(trace, out_path=out_path, show=args.show)

    print(f"[visual] saved_plot={out_path}")
    print(f"[visual] {_summary(series)}")


if __name__ == "__main__":
    main()
