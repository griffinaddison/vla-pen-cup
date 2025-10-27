import argparse
import torch
from vla_pen_cup.policy.diffusion_policy import DiffusionPolicy


def main():
    parser = argparse.ArgumentParser(description='Evaluate policy on real robot (placeholder)')
    parser.add_argument('--ckpt', type=str, required=True)
    args = parser.parse_args()
    policy = DiffusionPolicy()
    policy.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    policy.eval()
    print('Real robot evaluation not implemented yet.')


if __name__ == '__main__':
    main()
