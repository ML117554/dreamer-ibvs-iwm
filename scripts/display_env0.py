import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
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
        default="OpenGL",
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


def main():
    args = build_parser().parse_args()
    np.random.seed(66)

    env = gym.make(args.env_id, render_mode=args.render_mode, renderer=args.renderer)

    obs, reset_info = env.reset()

    print(f"env_id: {args.env_id}")
    print(f"action_space: {env.action_space}")
    print(f"observation keys: {list(obs.keys())}")
    print(f"reset_info: {reset_info}")

    try:
        for step in range(args.max_steps):
            action = env.action_space.sample().astype(np.float32)
            action = np.zeros(action.shape, dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)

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

            # if terminated or truncated:
            #     print("episode finished, resetting env.")
            #     obs, reset_info = env.reset()
            #     print(f"reset_info: {reset_info}")

            time.sleep(args.sleep)

    except KeyboardInterrupt:
        print("程序被手动终止")
    finally:
        env.close()


if __name__ == "__main__":
    main()
