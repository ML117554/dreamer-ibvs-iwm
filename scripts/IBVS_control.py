import argparse
import time
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import cv2
import gymnasium as gym
import numpy as np
from numpy.linalg import LinAlgError
from cvxopt import matrix, solvers
import panda_gym
import numpy as np
np.random.seed(4)

def cbf(env, action, alpha=0.5, gamma=0.1):
    def createR_6x6(R_3x3):
        R_6x6 = np.zeros((6, 6))
        R_6x6[:3, :3] = R_3x3
        R_6x6[3:, 3:] = R_3x3
        return R_6x6

    """
    其中包含了约束动作的单位(m/s),和控制速度动作的单位间的倍数
    alpha = 0.5对RL生成的最优决策没有什么影响，过小会让最优决策变得更加保守，运动缓慢


    gamma越大机械臂运动至目标相机位置的速度越快

    h_theshold=0.3,尝试对h<h_theshold的情况，进行actor网络cbf项梯度更新
    """

    task = env.unwrapped.task
    image_width = task.image_width
    image_height = task.image_height
    f_pixel = task.f_pixel
    u0, v0 = image_width / 2, image_height / 2
    points2camera = env.unwrapped.task.get_feature_points2camera()

    obs = env.unwrapped.task.get_obs()
    R_world2camera = env.unwrapped.task.getT_camera2world()[:3, :3].T
    R_world2camera_6x6 = createR_6x6(R_world2camera)
    Jaco_6x7 = env.unwrapped.task.get_Jacobian()

    # CBF
    A_list = []
    b_list = []
    for i in range(points2camera.shape[1]):
        X, Y, Z = points2camera[:, i]
        u, v = obs[2 * i] - u0, obs[2 * i + 1] - v0


        Lx = np.array([[-f_pixel / Z, 0, u / Z, u * v / f_pixel, -(f_pixel + u ** 2 / f_pixel), v],
                       [0, -f_pixel / Z, v / Z, f_pixel + v ** 2 / f_pixel, -u * v / f_pixel, -u]])

        b = np.array([u0 ** 2 - u ** 2, v0 ** 2 - v ** 2]).reshape(2, 1) / (u0 ** 2 + v0 ** 2)

        A = 2 * np.diag([u, v]) @ Lx @ R_world2camera_6x6 @ Jaco_6x7 / (u0 ** 2 + v0 ** 2)
        A_list.append(A)
        b_list.append(alpha * b)

    # 约束条件
    G_cbf = np.concatenate(A_list, axis=0)
    h_cbf = np.concatenate(b_list, axis=0)

    action_dim = action.shape[0]
    G_bound = np.vstack([np.eye(action_dim), -np.eye(action_dim)])
    h_bound = np.vstack([np.ones((action_dim, 1)), np.ones((action_dim, 1))])

    G = matrix(np.vstack([G_cbf, G_bound]))
    h = matrix(np.vstack([h_cbf, h_bound]))

    P = matrix(2 * np.eye(7))  # 二次项矩阵
    # assert action.shape == (3,) and action.dtype == np.float64,'input action format error'
    q = matrix(-2 * np.float64(action))  # 一次项向量
    options = {'show_progress': False, 'maxiters': 20}
    sol = solvers.qp(P, q, G, h, options=options)

    if sol["status"] != "optimal":
        print(f"QP status: {sol['status']}, fallback to clipped raw action")
        return np.clip(action, -1.0, 1.0).reshape(-1)

    action_cbf = np.array(sol['x'])
    residual = G_cbf @ action_cbf - h_cbf
    # print(f"CBF max violation: {residual.max():.6f}")
    # print(f"h(t)={h_min:.2f}")
    # print(action_cbf.reshape (-1))
    # print(action)
    # print()
    return action_cbf.reshape(-1)


def createR_6x6(R_3x3):
    R_6x6 = np.zeros((6, 6))
    R_6x6[:3, :3] = R_3x3
    R_6x6[3:, 3:] = R_3x3
    return R_6x6

def compute_Jacobian(env):
    # 像素焦距
    f_pixel = env.unwrapped.task.f_pixel
    u0, v0 = env.unwrapped.task.image_width / 2, env.unwrapped.task.image_height / 2
    points2camera = env.unwrapped.task.get_feature_points2camera()
    obs = env.unwrapped.task.get_obs()
    R_world2camera = env.unwrapped.task.getT_camera2world()[:3, :3].T
    R_world2camera_6x6 = createR_6x6(R_world2camera)
    Jaco_6x7 = env.unwrapped.task.get_Jacobian()

    A_list = []
    for i in range(points2camera.shape[1]):
        X, Y, Z = points2camera[:, i]
        # Z+=np.random.normal(0,0.1)
        u, v = obs[2 * i] - u0, obs[2 * i + 1] - v0
        Lx = np.array([[-f_pixel / Z, 0, u / Z, u * v / f_pixel, -(f_pixel + u ** 2 / f_pixel), v],
                       [0, -f_pixel / Z, v / Z, f_pixel + v ** 2 / f_pixel, -u * v / f_pixel, -u]])

        A =  Lx @ R_world2camera_6x6 @ Jaco_6x7
        A_list.append(A)


    # (8,7)
    Jacobian_vq2vpixels = np.concatenate(A_list, axis=0)

    return Jacobian_vq2vpixels


def format_points(points: np.ndarray) -> str:
    if points is None or points.shape != (4, 2) or not np.isfinite(points).all():
        return "None"
    return np.array2string(points, precision=3, suppress_small=True)


def build_parser():
    parser = argparse.ArgumentParser(description="IBVS controller and goal-image exporter.")
    parser.add_argument("--env-id", default="PandaIBVSEnv-v3")
    parser.add_argument("--render-mode", default="human", choices=["human", "rgb_array"])
    parser.add_argument("--renderer", default="Tiny", choices=["OpenGL", "Tiny"])
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--sleep", type=float, default=0.03)
    parser.add_argument("--show-camera", action="store_true")
    parser.add_argument("--export-goal-image", action="store_true", help="导出收敛后的真实相机灰度图。")
    parser.add_argument("--export-analytic-goal-image", action="store_true", help="导出解析生成的目标灰度图。")
    parser.add_argument("--goal-image-only", action="store_true")
    parser.add_argument(
        "--goal-image-path",
        default="generated/panda_ibvs_goal_camera_gray.png",
        help="Output path for the target grayscale image.",
    )
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=0.03,
        help="视觉伺服收敛阈值，单位像素。",
    )
    parser.add_argument(
        "--consecutive-success-steps",
        type=int,
        default=5,
        help="连续满足阈值多少步后判定收敛。",
    )
    parser.add_argument(
        "--disable-cbf",
        action="store_true",
        help="禁用 CBF，只使用阻尼伪逆控制。",
    )
    return parser


def export_analytic_goal_image(env, output_path: str) -> str:
    saved_path = env.unwrapped.task.save_goal_image(output_path)
    print(f"goal image saved to: {saved_path}")
    return saved_path


def export_camera_image(env, output_path: str) -> str:
    output = pathlib.Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image = env.unwrapped.task.get_camera_image()[:, :, 0]
    if not cv2.imwrite(str(output), image):
        raise RuntimeError(f"Failed to save camera image to {output}")
    saved_path = str(output.resolve())
    print(f"camera image saved to: {saved_path}")
    return saved_path


def main():
    args = build_parser().parse_args()
    np.random.seed(args.seed)

    env = gym.make(args.env_id, render_mode=args.render_mode, renderer=args.renderer)
    observation, _ = env.reset(seed=args.seed)
    del observation

    try:
        if args.export_analytic_goal_image or args.goal_image_only:
            export_analytic_goal_image(env, args.goal_image_path)
            if args.goal_image_only:
                return

        step = 0
        truncated = False
        terminated = False
        consecutive_success = 0
        converged = False
        # while not (terminated or truncated) and step < args.max_steps:
        while True:
            step += 1
            if args.show_camera:
                env.unwrapped.task.display_camera_image(detect_markers=True, display_target_points=True)
            pixel_error = (env.unwrapped.task.get_goal() - env.unwrapped.task.get_achieved_goal()).reshape(-1, 1)
            compare = env.unwrapped.task.compare_projected_and_detected_corners(print_result=False, return_image=False)
            red_pts = compare.get("direct_model_64")
            # print(f"step={step}, red_pts={format_points(red_pts)}")

            # print(env.unwrapped.task.get_goal(),env.unwrapped.task.get_achieved_goal())

            Jacobian_vq2vpixels = compute_Jacobian(env)
            try:
                damping = 0.001
                pinv = np.linalg.inv(
                    Jacobian_vq2vpixels.T @ Jacobian_vq2vpixels
                    + (damping ** 2) * np.eye(Jacobian_vq2vpixels.shape[1])
                ) @ Jacobian_vq2vpixels.T

                action = (pinv @ pixel_error).reshape(-1)*3
                if args.disable_cbf:
                    control_action = np.clip(action, -1.0, 1.0)
                else:
                    control_action = cbf(env, action)
                # control_action = np.zeros_like(control_action)

                observation, reward, terminated, truncated, info = env.step(control_action)

                del observation, reward

                mean_error = env.unwrapped.task.compute_error()[0]
                if mean_error < args.success_threshold:
                    consecutive_success += 1
                else:
                    consecutive_success = 0
                converged = consecutive_success >= args.consecutive_success_steps
                print(
                    f"step={step}, mean_error={mean_error:.3f}, "
                    f"is_out_of_fov={info.get('is_out_of_fov', False)}, "
                    f"consecutive_success={consecutive_success}, truncated={truncated}"
                )
                if converged:
                    print("visual servo converged")
                    if args.export_goal_image:
                        export_camera_image(env, args.goal_image_path)
                    break
            except LinAlgError as e:
                print(f"LinAlgError: {e}")
                break
            time.sleep(args.sleep)
        if args.export_goal_image and not converged:
            print("visual servo did not converge, camera image not exported")
    finally:
        env.close()

if __name__ == '__main__':
    main()


