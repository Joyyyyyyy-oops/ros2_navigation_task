#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

# 相对起点的偏移（单位：米）。起点=机器人出生点(world -3.2, 0)。
# 全部线段横/竖（与墙平行），4个障碍物各绕矩形圈，每圈回A房间起点
WAYPOINTS = [
    (0.0, 0.0),      # 起点 (-3.2, 0)
    (-1.0, 0.0),     # 到西车道
    (-1.0, 2.7),     # 西车道北
    (-1.0, -2.7),    # 西车道南
    (-0.9, -2.7),    # 障碍物1 循环入口
    (-0.9, -2.6),
    (0.9, -2.6),     # 绕障碍物1（矩形）
    (0.9, -1.0),
    (-0.9, -1.0),
    (-0.9, -2.6),    # 障碍物1 循环完成
    (2.2, -2.6),
    (2.2, -2.7),     # 东车道南
    (2.2, 2.7),      # 东车道北
    (2.4, 2.7),      # 障碍物2 循环入口
    (2.4, 2.1),
    (0.1, 2.1),      # 绕障碍物2（矩形）
    (0.1, -0.1),
    (2.4, -0.1),
    (2.4, 2.1),      # 障碍物2 循环完成
    (2.4, 0.5),
    (4.0, 0.5),      # 直线过门洞
    (4.2, 0.5),      # 到B西车道
    (4.2, -2.7),     # B西车道南
    (4.2, -2.9),     # 障碍物3 循环入口
    (6.2, -2.9),     # 绕障碍物3（矩形）
    (6.2, -0.9),
    (4.2, -0.9),
    (4.2, -2.9),     # 障碍物3 循环完成
    (4.2, 2.7),      # B西车道北
    (7.5, 2.7),      # 北侧连接
    (7.5, -2.7),     # B东车道南
    (7.4, -2.7),     # 障碍物4 循环入口
    (7.4, 0.8),      # 绕障碍物4（矩形）
    (5.5, 0.8),
    (5.5, 2.6),
    (7.4, 2.6),
    (7.4, 0.8),      # 障碍物4 循环完成
    (4.0, 0.8),
    (4.0, 0.5),      # 门洞东侧
    (2.7, 0.5),      # 直线穿回门洞
    (2.7, 0.0),
    (0.0, 0.0),      # 回到A房间起点（闭环）
]

LOOPS = 3            # 转三圈
LOOP_PAUSE = 3.0

LINEAR_SPEED = 0.08   # 只前进，不后退
ANGULAR_SPEED = 0.15
GOAL_TOLERANCE = 0.30
ANGLE_TOLERANCE = 0.15
MAX_STUCK_TRIES = 2
REORIENT_TIME = 2.0


def quat_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class AutoMapper(Node):
    def __init__(self):
        super().__init__('auto_mapper')
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.odom_sub = self.create_subscription(Odometry, 'odom', self.odom_cb, 10)
        self.pose = None
        self.start = None
        self.idx = 0
        self.loop = 0
        self.idle_until = None
        self.reorient_until = None
        self.stuck_tries = 0
        self.prev_check_time = None
        self.prev_check_pos = None
        self.create_timer(0.1, self.control_loop)

    def odom_cb(self, msg):
        p = msg.pose.pose
        x, y, yaw = p.position.x, p.position.y, quat_to_yaw(p.orientation)
        self.pose = (x, y, yaw)
        if self.start is None:
            self.start = (x, y, yaw)
            self.get_logger().info(f'已记录起点 odom: ({x:.2f}, {y:.2f})')

    def _target(self, offset):
        x0, y0, yaw0 = self.start
        ox, oy = offset
        tx = x0 + ox * math.cos(yaw0) - oy * math.sin(yaw0)
        ty = y0 + ox * math.sin(yaw0) + oy * math.cos(yaw0)
        return tx, ty

    def control_loop(self):
        if self.pose is None or self.start is None:
            return
        x, y, yaw = self.pose
        now = time.monotonic()

        if self.reorient_until is not None:
            if now < self.reorient_until:
                twist = Twist()
                twist.angular.z = ANGULAR_SPEED
                self.cmd_pub.publish(twist)
                return
            self.reorient_until = None
            self._reset_stuck()
            return

        if self.idle_until is not None:
            if now < self.idle_until:
                self.stop()
                return
            self.idle_until = None

        if self.idx >= len(WAYPOINTS):
            self.loop += 1
            self._reset_stuck()
            self.stop()
            if self.loop < LOOPS:
                self.idle_until = now + LOOP_PAUSE
                self.get_logger().info(
                    f'第 {self.loop} 圈完成，暂停 {LOOP_PAUSE}s 后开始下一圈')
                return
            self.get_logger().info(
                f'全部 {LOOPS} 圈完成，已停止（等10秒后保存地图，Ctrl+C 退出）')
            return

        tx, ty = self._target(WAYPOINTS[self.idx])
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy)
        target_yaw = math.atan2(dy, dx)
        angle_err = self._normalize(target_yaw - yaw)

        if dist < GOAL_TOLERANCE:
            self.get_logger().info(f'到达目标点 {self.idx}: ({tx:.1f}, {ty:.1f})')
            self.idx += 1
            self.stuck_tries = 0
            self._reset_stuck()
            self.stop()
            return

        twist = Twist()
        if abs(angle_err) > ANGLE_TOLERANCE:
            twist.angular.z = ANGULAR_SPEED if angle_err > 0 else -ANGULAR_SPEED
            self._reset_stuck()
        else:
            twist.linear.x = min(LINEAR_SPEED, max(0.05, 0.6 * dist))
            twist.angular.z = 1.2 * angle_err
            if self._check_stuck(x, y):
                self.stuck_tries += 1
                if self.stuck_tries >= MAX_STUCK_TRIES:
                    self.get_logger().warn(
                        f'目标点 {self.idx} 连续卡住 {MAX_STUCK_TRIES} 次，跳过继续')
                    self.idx += 1
                    self.stuck_tries = 0
                    self._reset_stuck()
                    self.stop()
                    return
                self.get_logger().warn('疑似卡住，原地转向调整后重试...')
                self.reorient_until = now + REORIENT_TIME
                self._reset_stuck()
                return
        self.cmd_pub.publish(twist)

    def _reset_stuck(self):
        self.prev_check_time = None
        self.prev_check_pos = None

    def _check_stuck(self, x, y):
        now = time.monotonic()
        if self.prev_check_time is None:
            self.prev_check_time = now
            self.prev_check_pos = (x, y)
            return False
        if now - self.prev_check_time >= 2.0:
            moved = math.hypot(x - self.prev_check_pos[0], y - self.prev_check_pos[1])
            self.prev_check_time = now
            self.prev_check_pos = (x, y)
            return moved < 0.03
        return False

    def stop(self):
        self.cmd_pub.publish(Twist())

    @staticmethod
    def _normalize(a):
        while a > math.pi:
            a -= 2 * math.pi
        while a < -math.pi:
            a += 2 * math.pi
        return a


def main():
    rclpy.init()
    node = AutoMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
