import argparse
import torch

from vla_pen_cup.env.sim_env import PenCupEnv
from vla_pen_cup.policy.diffusion_policy import DiffusionPolicy


def run_episode(env, policy, horizon, device='cpu'):
    """Run a single evaluation episode.

    This dummy implementation simply calls the policy with a zero timestep.
    You should replace it with your own inference loop and success check.
    """
    obs = env.reset()
    for _ in range(horizon):
        rgb = torch.tensor(obs['rgb'], dtype=torch.float32, device=device).permute(2, 0, 1) / 255.0
        rgb = rgb.unsqueeze(0).unsqueeze(0)
        timestep = torch.tensor([0], device=device)
        eps_pred = policy({'rgb': rgb}, timestep)
        action = eps_pred.squeeze().detach().cpu().numpy()[0]
        obs, _, done, _ = env.step(action)
        if done:
            break
    return False


def main():
    parser = argparse.ArgumentParser(description='Evaluate pen to cup policy in simulation')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    env = PenCupEnv()
    policy = DiffusionPolicy()
    policy.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    policy.to(args.device)
    policy.eval()
    success_count = 0
    for epi in range(args.episodes):
        success = run_episode(env, policy, args.horizon, device=args.device)
        success_count += int(success)
        print(f'Episode {epi}: success={success}')
    print(f'Success rate: {success_count}/{args.episodes}')


if __name__ == '__main__':
    main()
