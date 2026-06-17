import numpy as np
import math
import torch
import torch.nn as nn
from torch.distributions import Normal
from collections import deque
from env import Car2DEnv, generate_track
import pygame

LOOKBACK = 8
STATE_DIM = 9
ACTION_DIM = 2
MODEL_PATH = './car2d_model.pt'
LAPS_PER_TRACK = 1


class Policy(nn.Module):
    def __init__(self, lookback=8, state_dim=9, action_dim=2):
        super().__init__()
        self.lookback = lookback
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.in_dim = self.lookback * self.state_dim

        self.net = nn.Sequential(
            nn.Linear(self.in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, self.action_dim)
        )
        self.log_std = nn.Parameter(torch.zeros(1, self.action_dim), requires_grad=True)

    def forward(self, state):
        B, L, S = state.shape
        x = state.reshape(B, -1)
        raw_output = self.net(x)
        action_mean = torch.tanh(raw_output)
        action_std = torch.exp(self.log_std) * torch.ones_like(action_mean)
        return Normal(action_mean, action_std)


def eval():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    policy = Policy(lookback=LOOKBACK, state_dim=STATE_DIM, action_dim=ACTION_DIM).to(device)
    policy.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    policy.eval()

    env = Car2DEnv(render_mode='view')
    env.reset()
    lap_count = 0

    while env.running:
        env.handle_events()

        state = torch.from_numpy(env.state).float().unsqueeze(0).to(device)

        with torch.no_grad():
            action_dist = policy(state)
            action = action_dist.mean

        action_env = action.clamp(-1, 1).cpu().numpy()[0]
        steer, throttle = action_env

        env.update_car(steer, throttle)

        # Calculate progress (same logic as env.step)
        idx = env.car.curr_track_idx
        next_idx = (idx + 1) % len(env.track)
        p1 = env.track[idx]
        p2 = env.track[next_idx]
        track_dx, track_dy = p2[0] - p1[0], p2[1] - p1[1]
        segment_len = math.sqrt(track_dx**2 + track_dy**2) + 1e-6
        car_dx = env.car.x - env.car.prev_x
        car_dy = env.car.y - env.car.prev_y
        forward_progress = (car_dx * (track_dx / segment_len)) + (car_dy * (track_dy / segment_len))
        env.rewards.progress_reward += (forward_progress / env.total_track_length)

        collision = env.check_collision()
        if collision:
            env.reset(track=generate_track(env.Cx, env.Cy))
            lap_count = 0

        sensor_reading = env.get_sensor_readings()
        env.state_stack.append(sensor_reading)

        if env.rewards.progress_reward >= 1.0:
            lap_count += 1
            env.rewards.progress_reward = 0.0
            if lap_count >= LAPS_PER_TRACK:
                env.reset(track=generate_track(env.Cx, env.Cy))
                lap_count = 0

        env.render()

    pygame.quit()


if __name__ == '__main__':
    eval()
