import rclpy
from rclpy.node import Node
import torch
from vla_pen_cup.policy.diffusion_policy import DiffusionPolicy


class PolicyNode(Node):
    def __init__(self, ckpt_path, rate_hz=20.0):
        super().__init__('vla_policy_node')
        self.rate_hz = rate_hz
        self.policy = DiffusionPolicy()
        self.policy.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
        self.policy.eval()
        # TODO: add subscriptions and publishers

    def step(self):
        # Stub: implement camera reading and command publishing
        pass
