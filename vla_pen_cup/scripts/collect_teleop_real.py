import argparse
import os
import numpy as np
from vla_pen_cup.env.sim_env import PenCupEnv  # replace with real robot env when available


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str, default='data/teleop')
    parser.add_argument('--num_episodes', type=int, default=5)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    # TODO: replace PenCupEnv with real robot interface (ROS2)
    env = PenCupEnv()
    for epi in range(args.num_episodes):
        obs = env.reset()
        traj = {'rgb': [], 'action': [], 'done': []}
        done = False
        while not done:
            # For real robot, implement teleop via joystick or teach pendant
            action = np.zeros(5, dtype=np.float32)
            # Example: no movement (user should implement)
            obs, _, done_env, _ = env.step(action)
            traj['rgb'].append(obs['rgb'])
            traj['action'].append(action.copy())
            traj['done'].append(done_env)
            done = done_env
        for k in ['rgb', 'action', 'done']:
            traj[k] = np.array(traj[k])
        out_path = os.path.join(args.out_dir, f'real_demo_{epi:04d}.npz')
        np.savez_compressed(out_path, demos=[traj])
        print(f'saved {out_path}')


if __name__ == '__main__':
    main()
