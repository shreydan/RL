from env import generate_track, Car2DEnv
import torch
import torch.nn as nn
from torch.distributions import Normal
from copy import deepcopy
import numpy as np
from tqdm.auto import tqdm

NUM_EPISODES = 300
GROUP_SIZE = 64
BATCH_SIZE = 64
LOOKBACK = 8
STATE_DIM = 9
ACTION_DIM = 2
CLIP_EPS = 0.2
LR = 1e-4


class Policy(nn.Module):
    def __init__(self, lookback=8, state_dim=8, action_dim=2):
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


class GRPORollout:
    def __init__(self, num_envs=4):
        self.num_envs = num_envs

    def generate_new_track(self):
        dummy_env = Car2DEnv()
        self.track = generate_track(Cx=dummy_env.Cx, Cy=dummy_env.Cy)
        del dummy_env
        
    def reset(self):

        self.envs = [Car2DEnv(render_mode='rl') for _ in range(self.num_envs)]
        for env in self.envs:
            env.track = self.track
            env.reset(track=self.track)

        self.current_states = [env.state for env in self.envs]
        self.states = [[] for _ in range(self.num_envs)]
        self.rewards = [[] for _ in range(self.num_envs)]
        self.actions = [[] for _ in range(self.num_envs)]
        self.action_log_probs = [[] for _ in range(self.num_envs)]
        self.active_envs = [True for _ in range(self.num_envs)]
        
    @torch.no_grad()
    def rollout(self, policy_model):
        policy_model.eval()
        device = policy_model.log_std.device

        # run till all terminate
        while any(self.active_envs):
            # per env rollout loop
            for env_idx in range(self.num_envs):
                if not self.active_envs[env_idx]:
                    continue
    
                current_state = self.current_states[env_idx]
                current_state = torch.from_numpy(current_state).float().unsqueeze(0).to(device)
                action_dist = policy_model(current_state)
                action = action_dist.sample().clamp(-1, 1)
                action_log_prob = action_dist.log_prob(action).sum(dim=-1)
    
                action_env = action.cpu().numpy()[0]
                next_state, reward, terminated = self.envs[env_idx].step(action_env)
    
                self.states[env_idx].append(self.current_states[env_idx])
                self.current_states[env_idx] = next_state
                self.rewards[env_idx].append(reward)
                self.actions[env_idx].append(action_env)
                self.action_log_probs[env_idx].append(action_log_prob.item())
    
                if terminated:
                    self.active_envs[env_idx] = False

        self.rewards = [sum(env_rewards) for env_rewards in self.rewards]
        self.rewards = np.array(self.rewards).astype(np.float32)
        r_mean, r_std = self.rewards.mean(), self.rewards.std()
        self.advantages = (self.rewards - r_mean) / (r_std + 1e-8)

        return r_mean

    def flatten(self):
        """
        flatten all env states, actions, action_log_probs, advantages
        to make a dataset to update policy
        """

        all_states = []
        all_actions = []
        all_action_log_probs = []
        all_advantages = []
        for env_idx in range(self.num_envs):
            all_states.extend(self.states[env_idx])
            all_actions.extend(self.actions[env_idx])
            all_action_log_probs.extend(self.action_log_probs[env_idx])
            all_advantages.extend([self.advantages[env_idx]] * len(self.states[env_idx]))

        all_states = torch.from_numpy(np.array(all_states)).float()
        all_actions = torch.from_numpy(np.array(all_actions)).float()
        all_action_log_probs = torch.from_numpy(np.array(all_action_log_probs)).float()
        all_advantages = torch.from_numpy(np.array(all_advantages)).float()

        return all_states, all_actions, all_action_log_probs, all_advantages
    


if __name__ == '__main__':

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    roll = GRPORollout(num_envs=GROUP_SIZE)
    roll.generate_new_track()
    policy_model = Policy(lookback=LOOKBACK,state_dim=STATE_DIM,action_dim=ACTION_DIM).to(device)
    old_policy_model = Policy(lookback=LOOKBACK,state_dim=STATE_DIM,action_dim=ACTION_DIM).to(device)
    optim = torch.optim.Adam(policy_model.parameters(), lr=LR)

    episode_rewards = []
    episode_losses = []

    for EPISODE_IDX in tqdm(range(NUM_EPISODES)):

        if EPISODE_IDX>25 and EPISODE_IDX%10 == 0:
            roll.generate_new_track() # change track every 10 episodes after 100 episodes

        roll.reset()
        old_policy_model.load_state_dict(policy_model.state_dict())
        
        avg_reward = roll.rollout(old_policy_model)
        episode_rewards.append(float(avg_reward))

        states, actions, old_log_probs, advantages = roll.flatten()

        dataset_size = states.shape[0]

        batch_size = min(BATCH_SIZE, dataset_size)

        # POLICY UPDATION
        policy_model.train()
        episode_loss = 0
        update_step = 0
        for epoch in range(2):
            indices = torch.randperm(dataset_size)
            for idx in range(0, dataset_size, batch_size):
                update_step += 1
                batch_idx = indices[idx:idx+batch_size]

                batch_states = states[batch_idx].to(device)
                batch_actions = actions[batch_idx].to(device)
                batch_old_log_probs = old_log_probs[batch_idx].to(device)
                batch_advantages = advantages[batch_idx].to(device)

                new_action_dist = policy_model(batch_states)
                batch_new_log_probs = new_action_dist.log_prob(batch_actions).sum(dim=-1)

                ratios = torch.exp(batch_new_log_probs - batch_old_log_probs)
                surrogate1 = ratios * batch_advantages
                surrogate2 = torch.clamp(ratios, 1-CLIP_EPS, 1+CLIP_EPS) * batch_advantages
                entropy = new_action_dist.entropy().mean()
                loss = -torch.min(surrogate1, surrogate2).mean() - 0.01 * entropy

                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_model.parameters(),max_norm=1.0)
                optim.step()

                episode_loss += loss.item()

        episode_loss /= update_step
        episode_losses.append(episode_loss)

        if EPISODE_IDX%5==0:
            print(f"EPISODE {EPISODE_IDX+1}/{NUM_EPISODES}: reward: {avg_reward:.3f} | loss: {episode_loss:.3f}")

        torch.save(policy_model.state_dict(),'./car2d_model.pt')