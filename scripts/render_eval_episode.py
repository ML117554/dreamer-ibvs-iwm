import argparse
import pathlib
import time

import cv2
import imageio.v2 as imageio
import numpy as np


def default_episode_path() -> pathlib.Path:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    # return repo_root / "logdir/panda_v3/20260615_210218_panda_dense_v3/train_eps/20260615T210220-8fccb80ec7564a068f6e781aeb8a500b-51.npz"
    return repo_root / "logdir/panda_v3/20260617_112311_panda_dense_v3/train_eps/20260617T112313-9dab76e1513e48c1b4d124fb59ba2a2d-51.npz"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render saved eval episode frames and goal images from an NPZ episode."
    )

    parser.add_argument(
        "--episode-path",
        type=pathlib.Path,
        default=default_episode_path(),
        help="Path to the saved eval episode .npz file.",
    )
    parser.add_argument("--start", type=int, default=0, help="Start frame index.")
    parser.add_argument("--max-frames", type=int, default=0, help="Maximum number of frames to render. 0 means all.")
    parser.add_argument("--fps", type=float, default=8.0, help="Playback FPS.")
    parser.add_argument("--scale", type=int, default=8, help="Nearest-neighbor display scale for 64x64 images.")
    parser.add_argument("--window-name", default="eval_episode_frames", help="OpenCV window name.")
    parser.add_argument("--save-gif", type=pathlib.Path, default=None, help="Optional output GIF path.")
    parser.add_argument("--no-display", action="store_true", help="Do not open an OpenCV window.")
    return parser


def to_gray_2d(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] == 1:
        return image[..., 0]
    if image.ndim == 2:
        return image
    raise ValueError(f"Expected a grayscale image shaped (H, W) or (H, W, 1), got {image.shape}")


def make_panel(image: np.ndarray, scale: int) -> np.ndarray:
    gray = to_gray_2d(image).astype(np.uint8)
    panel = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if scale > 1:
        panel = cv2.resize(
            panel,
            (panel.shape[1] * scale, panel.shape[0] * scale),
            interpolation=cv2.INTER_NEAREST,
        )
    return panel


def annotate(canvas: np.ndarray, episode: dict, frame_idx: int, current_width: int) -> None:
    reward = float(episode["reward"][frame_idx]) if "reward" in episode else 0.0
    is_first = bool(episode["is_first"][frame_idx]) if "is_first" in episode else False
    is_last = bool(episode["is_last"][frame_idx]) if "is_last" in episode else False
    text_color = (30, 30, 30)
    cv2.putText(
        canvas,
        f"frame={frame_idx:03d} reward={reward:+.4f} first={is_first} last={is_last}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        text_color,
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "current image",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        text_color,
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "goal image",
        (current_width + 24, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        text_color,
        1,
        lineType=cv2.LINE_AA,
    )


def compose_frame(episode: dict, frame_idx: int, scale: int) -> np.ndarray:
    current_panel = make_panel(episode["image"][frame_idx], scale)
    goal_panel = make_panel(episode["goal_image"][frame_idx], scale)
    gap = np.full((current_panel.shape[0], 16, 3), 255, dtype=np.uint8)
    top = np.concatenate([current_panel, gap, goal_panel], axis=1)
    header = np.full((64, top.shape[1], 3), 245, dtype=np.uint8)
    annotate(header, episode, frame_idx, current_panel.shape[1] + gap.shape[1])
    return np.concatenate([header, top], axis=0)


def load_episode(path: pathlib.Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Episode file not found: {path}")
    with np.load(path) as data:
        episode = {key: data[key] for key in data.files}
    if "image" not in episode or "goal_image" not in episode:
        raise KeyError("Episode file must contain 'image' and 'goal_image'.")
    return episode


def frame_indices(num_frames: int, start: int, max_frames: int) -> list[int]:
    start = max(0, start)
    stop = num_frames if max_frames <= 0 else min(num_frames, start + max_frames)
    return list(range(start, stop))


def maybe_save_gif(output_path: pathlib.Path, frames_bgr: list[np.ndarray], fps: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_bgr]
    imageio.mimsave(output_path, frames_rgb, format="GIF", fps=fps)


def main() -> None:
    args = build_parser().parse_args()
    episode = load_episode(args.episode_path.expanduser())
    indices = frame_indices(len(episode["image"]), args.start, args.max_frames)
    if not indices:
        raise ValueError("No frames selected.")

    canvases = [compose_frame(episode, idx, args.scale) for idx in indices]

    if args.save_gif is not None:
        maybe_save_gif(args.save_gif.expanduser(), canvases, args.fps)
        print(f"gif saved to: {args.save_gif.expanduser().resolve()}")

    if args.no_display:
        return

    delay = max(int(round(1000.0 / max(args.fps, 1e-6))), 1)
    try:
        for canvas in canvases:
            cv2.imshow(args.window_name, canvas)
            key = cv2.waitKey(delay) & 0xFF
            if key in (27, ord("q")):
                break
            time.sleep(0.0)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
