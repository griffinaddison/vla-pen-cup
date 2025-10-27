import argparse
import os
import numpy as np
import cv2
from vla_pen_cup.env.sim_env import PenCupEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str, default='data/teleop')
    parser.add_argument('--num_episodes', type=int, default=10)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    env = PenCupEnv()
    for epi in range(args.num_episodes):
        obs = env.reset()
        traj = {'rgb': [], 'action': [], 'done': []}
        done = False
        while not done:
            frame = obs['rgb']
            cv2.imshow('teleop', frame[:, :, ::-1])
            key = cv2.waitKey(10) & 0xFF
            action = np.zeros(5, dtype=np.float32)
            if key == ord('w'):
                action[1] += 0.01
            if key == ord('s'):
                action[1] -= 0.01
            if key == ord('a'):
                action[0] -= 0.01
            if key == ord('d'):
                action[0] += 0.01
            if key == ord('q'):
                action[2] += 0.01
            if key == ord('e'):
                action[2] -= 0.01
            if key == ord('y'):
                action[3] += 0.05
            if key == ord('u'):
                action[3] -= 0.05
            if key == 27:
                done = True
                break
            obs, _, done_env, _ = env.step(action)
            traj['rgb'].append(frame)
            traj['action'].append(action.copy())
            traj['done'].append(done_env)
            done = done_env
        for k in ['rgb', 'action', 'done']:
            traj[k] = np.array(traj[k])
        out_path = os.path.join(args.out_dir, f'demo_{epi:04d}.npz')
        np.savez_compressed(out_path, demos=[traj])
        print(f'saved {out_path}')
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
