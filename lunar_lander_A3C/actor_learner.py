import torch
from torch import nn, functional as F
import gymnasium as gym
import numpy as np

from tqdm import tqdm

from collections import defaultdict

class policyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.model(x)
    

class ValueNet(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.model(x).squeeze(-1) 
    

class ActorLearner:
    def __init__(self, env: gym.Env, state_dim, action_dim, lr_policy=1e-2, lr_value_func=1e-2, gamma=0.99, device=torch.device('cuda' if torch.cuda.is_available() else "cpu")):
        self.env = env
        self.policy = policyNet(state_dim, action_dim).to(self.device)
        self.value_func = ValueNet(state_dim).to(self.device)
        self.optimizer_policy = torch.optim.Adam(self.policy.parameters(), lr=lr_policy)
        self.optimizer_value_func = torch.optim.Adam(self.value_func.parameters(), lr=lr_value_func)

        self.lr_policy = lr_policy
        self.lr_value_func = lr_value_func
        self.gamma = gamma
        self.device = device

    def get_action(self, state):
        x = torch.tensor(state, dtype=torch.float32, device=self.device)
        logits = self.policy(x)
        dist = torch.distributions.Categorical(logits = logits)
        action = dist.sample()

        return action.item(), dist.log_prob(action)


    def update(self, action, state, next_state, reward, log_probs, terminated, i):
        state = torch.tensor(state, dtype=torch.float32, device=self.device)
        next_state = torch.tensor(next_state, dtype=torch.float32, device=self.device)
        v_s = self.value_func(state)

        with torch.no_grad():
            v_ns = self.value(next_state)
            target = reward + self.gamma * v_ns
            adv = target - v_s
        
        policy_loss = - (log_probs * adv.detach() * i).sum()
        value_loss = F.mse_loss(v_s.detach(), target.detach())

        self.optimizer_policy.zero_grad()
        policy_loss.backward()
        self.optimizer_policy.step()

        self.optimizer_value_func.zero_grad()
        value_loss.backward()
        self.optimizer_value_func.step()

        return float(policy_loss.item()), float(value_loss.item())

def main():
    num_episodes = 100_000
    env = gym.make("LunarLander-v2")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = ActorLearner(env, state_dim, action_dim)

    for episode in tqdm(range(num_episodes)):
        obs, info = env.reset()
        done = False
        episode_reward = 0.0
        episode_losses = []
        episode_losses_value_func = []
        i = 0
        while not done:
            action, log_prob = agent.get_action(obs)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            loss_policy, loss_value_func = agent.update(action, obs, next_state, reward, log_prob, terminated, i)
            episode_losses.append(loss_policy)
            episode_losses_value_func.append(loss_value_func)
            i = agent.gamma * i
            episode_reward += reward
            obs = next_state

        print(f"Episode {episode}: Reward={episode_reward:.1f}, Loss Policy={np.mean(episode_losses):.1f}, Loss Value Func={np.mean(episode_losses_value_func):.1f}")

    env.close()

if __name__ == "__main__":
    main()