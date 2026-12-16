import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import gymnasium as gym
import panda_gym
import numpy as np
import time


# 定义绘制坐标系的函数
def draw_link_coordinate_system(
        link_id,
        arm_id,
        client,
        axis_length=0.2,  # 坐标系轴的长度
        line_width=2  # 坐标系轴线宽
):
    """
    绘制单个Link的坐标系
    :param link_id: Link的ID
    :param arm_id: 机械臂的Body ID
    :param axis_length: 坐标系轴的长度
    :param line_width: 轴线宽
    """
    # 获取Link的世界坐标位置和姿态（四元数）
    """
    link质心在world frame中的位置
    position_linkcom_world, world_rotation_linkcom,
    
    link质心在link frame中的位置(link frame和joint frame共原点)
    position_linkcom_frame, frame_rotation_linkcom,
    
    link frame在world frame中的位置
    position_frame_world, world_rotation_frame,
    
    linearVelocity_linkcom_world, angularVelocity_linkcom_world
    """
    link_state = client.getLinkState(arm_id, link_id, computeForwardKinematics=True)
    # link frame位姿
    link_pos = np.array(link_state[4])
    link_orn = np.array(link_state[5])
    # if link_id==11:
    #     print(link_pos)

    # # link 质心位姿
    # link_pos = np.array(link_state[0])
    # link_orn = np.array(link_state[1])

    # 将四元数转换为旋转矩阵，计算各轴的方向
    rot_matrix = client.getMatrixFromQuaternion(link_orn)
    rot_matrix = np.array(rot_matrix).reshape(3, 3)

    # 计算X/Y/Z轴的末端点
    x_axis_end = link_pos + rot_matrix[:, 0] * axis_length
    y_axis_end = link_pos + rot_matrix[:, 1] * axis_length
    z_axis_end = link_pos + rot_matrix[:, 2] * axis_length

    # 绘制X轴（红色）、Y轴（绿色）、Z轴（蓝色）
    client.addUserDebugLine(
        link_pos, x_axis_end,
        lineColorRGB=[1, 0, 0], lineWidth=line_width, lifeTime=0.05
    )
    client.addUserDebugLine(
        link_pos, y_axis_end,
        lineColorRGB=[0, 1, 0], lineWidth=line_width, lifeTime=0.05
    )
    client.addUserDebugLine(
        link_pos, z_axis_end,
        lineColorRGB=[0, 0, 1], lineWidth=line_width, lifeTime=0.05
    )
    # 绘制Link ID标签

    if link_id==0 or link_id==4:
        client.addUserDebugText(
            text=f"Link {link_id},{link_id+1}",
            textPosition=link_pos + np.array([-axis_length/4, -axis_length, 0]),  # 标签在坐标系上方
            textColorRGB=[0, 0, 0],  # 白色文字
            lifeTime=0.05
        )
    elif link_id==1 or link_id==5:
        pass

    else:
        client.addUserDebugText(
            text=f"Link {link_id}",
            textPosition=link_pos + np.array([-axis_length/8, -axis_length, 0]),  # 标签在坐标系上方
            textColorRGB=[0, 0, 0],
            lifeTime=0.05
        )



if __name__ == '__main__':
    # 创建环境（启用human渲染模式）
    env = gym.make('PandaIBVSEnv-v3', render_mode="human")
    # 重置环境
    env.reset()
    # print(env.unwrapped.task._compute_f_pixel())
    # 获取PyBullet客户端ID和机械臂ID
    pybullet_client = env.unwrapped.task.physics_client
    arm_id = env.unwrapped.task.arm_id

    # Panda机械臂的所有Link ID（从原代码注释中提取的0-13）
    all_link_ids = list(range(14))  # Link 0到13
    all_link_ids = all_link_ids[:7]+[11]+[8]+[12]

    try:
        # 循环显示坐标系（直到手动关闭窗口）
        while True:
            a = np.zeros(7)
            a[-2]=-0.2
            # env.step(a)
            # 遍历所有Link，绘制每个Link的坐标系
            env.unwrapped.task.display_camera_image(detect_markers=False, display_target_points=False)
            for link_id in all_link_ids:
                draw_link_coordinate_system(link_id, arm_id, pybullet_client)

            # 控制刷新率
            time.sleep(0.03)


    except KeyboardInterrupt:
        # 捕获Ctrl+C，优雅关闭环境
        print("程序被手动终止")
    finally:
        # 关闭环境
        env.close()
