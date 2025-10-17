import torch
import gymnasium as gym
import numpy as np
from collections import defaultdict
from tqdm import tqdm

from torch import nn

class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
    
    def forward(self, x):
        return self.model(x)
    
    
class LunarLanderAgent:
    def __init__(self, state_dim, action_dim, lr=1e-2, gamma=0.99):
        self.policy = PolicyNet(state_dim, action_dim)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma

    @torch.no_grad()
    def get_action(self, state):
        probs = self.policy(torch.tensor(state, dtype=torch.float32))
        dist = torch.distributions.Categorical(logits = probs)
        action = dist.sample()

        return action.item(), dist.log_prob(action)

    def update(self, rewards, log_probs):
        """
        Update policy using REINFORCE algorithm.

        This method implements the REINFORCE update rule:
        G = r + γ * G
        θ = θ + α * ∇_θ log π(a|s) * G

        Parameters:
        -----------
        state : tuple[float, float, float, float, float]
        action : int
        reward : float
        terminated : bool
        """
        # compute discounted returns G_t (backwards)
        G = 0.0
        returns = []
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.append(G)
        returns.reverse()
        returns = torch.tensor(returns, dtype=torch.float32)

        # optional: normalize returns to reduce variance
        if returns.std() > 0:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        log_probs_t = torch.stack(log_probs)  # shape [T]
        loss = -(log_probs_t * returns).sum()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())    


def main():
    num_episodes = 1000
    env = gym.make("LunarLander-v2")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = LunarLanderAgent(state_dim, action_dim)
    
    for episode in tqdm(range(num_episodes)):
        obs, info = env.reset()
        done = False

        rewards = []
        log_probs = []

        while not done:
            action, log_prob = agent.get_action(obs)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            rewards.append(reward)
            log_probs.append(log_prob)

            if done:
                break
            obs = next_state
        
        agent.update(rewards, log_probs)

        if episode % 100 == 0:
            print(f"Episode {episode}: Reward={np.mean(rewards):.1f}")

    env.close()

if __name__ == "__main__":
    main()

