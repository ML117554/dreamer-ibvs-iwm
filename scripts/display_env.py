import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import cv2
import gymnasium as gym
import numpy as np

import panda_gym


def build_parser():
    parser = argparse.ArgumentParser(description="Random-action viewer for Panda IBVS env.")
    parser.add_argument("--env-id", default="PandaIBVSEnv-v3", help="Gymnasium env id.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--max-steps", type=int, default=200, help="Max environment steps.")
    parser.add_argument("--sleep", type=float, default=0.05, help="Sleep time between steps.")
    parser.add_argument(
        "--render-mode",
        default="rgb_array",
        choices=["human", "rgb_array"],
        help="PyBullet render mode.",
    )
    parser.add_argument(
        "--renderer",
        default="Tiny",
        choices=["OpenGL", "Tiny"],
        help="PyBullet renderer.",
    )
    parser.add_argument(
        "--show-camera",
        action="store_true",
        help="Display the hand-eye camera image with OpenCV.",
    )
    parser.add_argument(
        "--compare-corners",
        action="store_true",
        help="Print projected corners vs detected corners every step.",
    )
    return parser


def format_array(value: np.ndarray) -> str:
    return np.array2string(np.asarray(value), precision=3, suppress_small=True)


def print_corner_compare(compare: dict) -> None:
    print("[corner-compare] projected_64:")
    print(format_array(compare["projected_64"]))

    items = [
        ("direct_raw_64", "direct_raw_error_px", "direct_raw_mean_error_px"),
        ("direct_crop_64", "direct_crop_error_px", "direct_crop_mean_error_px"),
        ("direct_model_64", "direct_model_error_px", "direct_model_mean_error_px"),
        ("detected_64", "rectified_error_px", "mean_error_px"),
    ]
    for quad_key, err_key, mean_key in items:
        quad = np.asarray(compare[quad_key])
        if quad.shape != (4, 2) or not np.isfinite(quad).all():
            print(f"[corner-compare] {quad_key}: None")
            continue
        print(f"[corner-compare] {quad_key}:")
        print(format_array(quad))
        print(
            f"[corner-compare] {err_key}: {format_array(compare[err_key])}, "
            f"mean={float(compare[mean_key]):.3f}"
        )


def draw_feature_points(image: np.ndarray, pts: np.ndarray, scale: int) -> None:
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        return
    pts_int = np.round(pts * scale).astype(np.int32)
    cv2.polylines(image, [pts_int], isClosed=True, color=(255, 0, 0), thickness=1, lineType=cv2.LINE_AA)
    for idx, point in enumerate(pts_int, start=1):
        cv2.circle(image, tuple(point), 3, (255, 0, 0), -1, lineType=cv2.LINE_AA)
        cv2.putText(
            image,
            str(idx),
            (int(point[0] + 5), int(point[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            1,
            lineType=cv2.LINE_AA,
        )


def show_image_obs_frame(
    image: np.ndarray,
    feature_pts: np.ndarray | None = None,
    window_name: str = "hand_eye_image_obs",
    scale: int = 8,
) -> bool:
    if image is None:
        return True
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    if image.ndim != 2:
        return True
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if scale > 1:
        bgr = cv2.resize(
            bgr,
            (bgr.shape[1] * scale, bgr.shape[0] * scale),
            interpolation=cv2.INTER_NEAREST,
        )
    if feature_pts is not None:
        draw_feature_points(bgr, feature_pts, scale)
    cv2.imshow(window_name, bgr)
    key = cv2.waitKey(1) & 0xFF
    return key not in (27, ord("q"))


def main():
    args = build_parser().parse_args()
    np.random.seed(66)

    env = gym.make(args.env_id, render_mode=args.render_mode, renderer=args.renderer)
    env.reset()

    obs, reset_info = env.reset()

    print(f"env_id: {args.env_id}")
    print(f"action_space: {env.action_space}")
    print(f"observation keys: {list(obs.keys())}")
    print(f"reset_info: {reset_info}")

    try:
        if args.render_mode == "rgb_array":
            if not show_image_obs_frame(
                env.unwrapped.task.get_image_obs(),
                env.unwrapped.task.get_feature_pts_in_camera(),
            ):
                return

        for step in range(args.max_steps):
            action = env.action_space.sample().astype(np.float32)
            action = np.zeros(action.shape, dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            # print(env.render().shape)

            print(f"\nstep: {step}")
            print(f"action: {np.array2string(action, precision=3, suppress_small=True)}")
            print(f"reward: {reward}")
            print(f"terminated: {terminated}, truncated: {truncated}")
            print(f"info: {info}")

            if args.compare_corners:
                compare = env.unwrapped.task.compare_projected_and_detected_corners(
                    print_result=False,
                    return_image=False,
                )
                print_corner_compare(compare)

            if args.show_camera:
                env.unwrapped.task.display_camera_image(
                    detect_markers=True,
                    display_target_points=True,
                )
            if args.render_mode == "rgb_array":
                if not show_image_obs_frame(
                    env.unwrapped.task.get_image_obs(),
                    env.unwrapped.task.get_feature_pts_in_camera(),
                ):
                    break

            # if terminated or truncated:
            #     print("episode finished, resetting env.")
            #     obs, reset_info = env.reset()
            #     print(f"reset_info: {reset_info}")

            time.sleep(args.sleep)

    except KeyboardInterrupt:
        print("程序被手动终止")
    finally:
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    np.random.seed(66)
    main()
