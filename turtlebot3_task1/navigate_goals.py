#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
import sys

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import yaml


def quaternion_from_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class GoalNavigator(Node):
    def __init__(self, goals):
        super().__init__('navigate_goals')
        self.goals = goals
        self.client = ActionClient(self, NavigateToPose, '/navigate_to_pose')

    def wait_for_server(self, timeout_sec=10.0):
        if not self.client.wait_for_server(timeout_sec=timeout_sec):
            self.get_logger().error('Nav2 navigate_to_pose 服务不可用，请确认 Nav2 已启动')
            return False
        self.get_logger().info('已连接到 /navigate_to_pose')
        return True

    def feedback_cb(self, feedback_msg):
        fb = feedback_msg.feedback
        self.get_logger().info(f'  反馈: 剩余距离 {fb.distance_remaining:.2f} m')

    def run(self):
        for i, goal_info in enumerate(self.goals):
            name = goal_info.get('name', f'目标{i+1}')
            x = goal_info['x']
            y = goal_info['y']
            yaw = goal_info.get('yaw', 0.0)

            self.get_logger().info(f'[{i+1}/{len(self.goals)}] 正在前往: {name} ({x}, {y})')

            goal_msg = NavigateToPose.Goal()
            goal_msg.pose.header.frame_id = 'map'
            goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
            goal_msg.pose.pose.position.x = x
            goal_msg.pose.pose.position.y = y
            q = quaternion_from_yaw(yaw)
            goal_msg.pose.pose.orientation.x = q[0]
            goal_msg.pose.pose.orientation.y = q[1]
            goal_msg.pose.pose.orientation.z = q[2]
            goal_msg.pose.pose.orientation.w = q[3]

            send_future = self.client.send_goal_async(goal_msg, feedback_callback=self.feedback_cb)
            rclpy.spin_until_future_complete(self, send_future)
            goal_handle = send_future.result()

            if goal_handle is None or not goal_handle.accepted:
                self.get_logger().error(f'目标 {name} 被 Nav2 拒绝')
                continue

            self.get_logger().info(f'目标 {name} 已接受，开始导航...')
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future)

            status = result_future.result().status
            if status == GoalStatus.STATUS_SUCCEEDED:
                self.get_logger().info(f'✓ 到达目标: {name}')
            else:
                self.get_logger().warn(f'✗ 目标未完成: {name} (状态码 {status})')

        self.get_logger().info('所有目标点执行完毕')


def load_goals(yaml_path):
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return data['goals']


def main():
    rclpy.init()
    goals_path = sys.argv[1] if len(sys.argv) > 1 else \
        '/home/zhao/ros2_ws/src/turtlebot3_task1/config/goals.yaml'

    try:
        goals = load_goals(goals_path)
    except Exception as e:
        rclpy.logging.get_logger('navigate_goals').error(f'读取目标点配置文件失败: {e}')
        rclpy.shutdown()
        return

    node = GoalNavigator(goals)
    if node.wait_for_server():
        try:
            node.run()
        except KeyboardInterrupt:
            node.get_logger().info('手动中断')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
