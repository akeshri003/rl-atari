import torch
import gymnasium as gym
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from torch import nn

class QNetwork(nn.Module):
    def __init__(self):
        super(QNetwork, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
        self._init_weights()

    def _init_weights(self):
        for layer in self.model:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                nn.init.constant_(layer.bias, 0)

    def forward(self, x):
        return self.model(x)




class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, device: torch.device):
        self. capacity = capacity
        self.device = device

        self.s = np.zeros((capacity, obs_dim), dtype = np.float32)
        self.a = np.zeros((capacity, 1),       dtype=np.int64)
        self.r = np.zeros((capacity, 1),       dtype=np.float32)
        self.s2 = np.zeros((capacity, obs_dim),dtype=np.float32)
        self.d = np.zeros((capacity, 1),       dtype=np.float32)
    
        self.idx = 0
        self.size = 0
    

    def add(self, s, a, r, s2, done):
        i = self.idx % self.capacity

        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.s2[i] = s2
        self.d[i] = float(done)

        self.idx += 1

        self.size = min(self.capacity, self.size + 1)
    

    def sample(self, batch_size: int):
        idxs = np.random.randint(0, self.size, size=batch_size)

        s   = torch.as_tensor(self.s[idxs],  device=self.device)
        a   = torch.as_tensor(self.a[idxs],  device=self.device)
        r   = torch.as_tensor(self.r[idxs],  device=self.device)
        s2  = torch.as_tensor(self.s2[idxs], device=self.device)
        d   = torch.as_tensor(self.d[idxs],  device=self.device)
        return s, a, r, s2, d
    

    def __len__(self):
        return self.size



class CartPoleAgent:
    def __init__(self, env: gym.Env, learning_rate: float, initial_epsilon: float, epsilon_decay: float, final_epsilon: float, discount_factor: float = 0.95, log_dir: str = None):
        self.env = env
        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")

        self.q_values = QNetwork().to(self.device)
        self.q_cap: QNetwork = QNetwork().to(self.device)
        self.q_cap.eval()

        self.optim = torch.optim.Adam(self.q_values.parameters(), lr = learning_rate)

        self.lr = learning_rate
        self.gamma = discount_factor

        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        self.obs_dim = env.observation_space.shape[0]
        self.replay = ReplayBuffer(100_000, self.obs_dim, self.device)
        
        # TensorBoard logging
        if log_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_dir = f"runs/cartpole_dqn_{timestamp}"
        
        self.writer = SummaryWriter(log_dir)
        self.log_dir = log_dir
        
        # Training metrics
        self.episode_rewards = []
        self.episode_losses = []
        self.episode_count = 0


    def get_action(self, obs) -> int:
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.q_values(x).argmax(dim=1).item()
    

    def train_step(self, batch_size=64):
        if len(self.replay) < batch_size: 
            return None
        s, a, r, s2, d = self.replay.sample(batch_size)

        q_sa = self.q_values(s).gather(1, a)  # [B,1]
        with torch.no_grad():
            max_q_next = self.q_cap(s2).max(dim=1, keepdim=True)[0]
            target = r + self.gamma * (1.0 - d) * max_q_next

        # we are using the samples from replay experience to improve q-value approximation function.
        loss = torch.nn.functional.smooth_l1_loss(q_sa, target)
        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_values.parameters(), 10.0)
        self.optim.step()
        return loss.item()
    
    def save_model(self, filepath: str = None):
        """Save the current model weights and optimizer state"""
        if filepath is None:
            filepath = os.path.join(self.log_dir, "model_checkpoint.pth")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        checkpoint = {
            'q_values_state_dict': self.q_values.state_dict(),
            'q_cap_state_dict': self.q_cap.state_dict(),
            'optimizer_state_dict': self.optim.state_dict(),
            'epsilon': self.epsilon,
            'episode_count': self.episode_count,
            'hyperparameters': {
                'learning_rate': self.lr,
                'gamma': self.gamma,
                'epsilon_decay': self.epsilon_decay,
                'final_epsilon': self.final_epsilon
            }
        }
        
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model weights and optimizer state from checkpoint"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.q_values.load_state_dict(checkpoint['q_values_state_dict'])
        self.q_cap.load_state_dict(checkpoint['q_cap_state_dict'])
        self.optim.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.episode_count = checkpoint['episode_count']
        
        print(f"Model loaded from {filepath}")
        print(f"Resumed from episode {self.episode_count} with epsilon {self.epsilon:.4f}")
    
    def log_episode(self, episode_reward: float, episode_loss: float = None):
        """Log episode metrics to TensorBoard"""
        self.episode_count += 1
        self.episode_rewards.append(episode_reward)
        
        if episode_loss is not None:
            self.episode_losses.append(episode_loss)
        
        # Log to TensorBoard
        self.writer.add_scalar('Episode/Reward', episode_reward, self.episode_count)
        self.writer.add_scalar('Episode/Epsilon', self.epsilon, self.episode_count)
        
        if episode_loss is not None:
            self.writer.add_scalar('Episode/Loss', episode_loss, self.episode_count)
        
        # Log moving averages
        if len(self.episode_rewards) >= 100:
            avg_reward = np.mean(self.episode_rewards[-100:])
            self.writer.add_scalar('Episode/Average_Reward_100', avg_reward, self.episode_count)
        
        if len(self.episode_losses) >= 100:
            avg_loss = np.mean(self.episode_losses[-100:])
            self.writer.add_scalar('Episode/Average_Loss_100', avg_loss, self.episode_count)
    
    def close_logging(self):
        """Close TensorBoard writer"""
        self.writer.close()


def test_agent(agent: CartPoleAgent, env: gym.Env, num_episodes: int = 100):
    total_rewards = []

    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for _ in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.get_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            obs = next_obs
        total_rewards.append(episode_reward)
    
    agent.epsilon = old_epsilon
    win_rate = np.mean(np.array(total_rewards) >= 475)  # CartPole-v1 solved at 475
    average_reward = np.mean(total_rewards)
    print(f"Test Results over {num_episodes} episodes:")
    print(f"Win Rate (>=475): {win_rate:.1%}")
    print(f"Average Reward: {average_reward:.3f}")
    print(f"Standard Deviation: {np.std(total_rewards):.3f}")
    return average_reward


def load_and_test_model(model_path: str, num_test_episodes: int = 100):
    """Load a saved model and test its performance"""
    env = gym.make("CartPole-v1", render_mode="None")
    
    # Create agent with default parameters (will be overridden by loaded model)
    agent = CartPoleAgent(env, 0.01, 0.99, 0.995, 0.01, 0.95)
    
    # Load the saved model
    agent.load_model(model_path)
    
    print(f"Testing loaded model for {num_test_episodes} episodes...")
    avg_reward = test_agent(agent, env, num_test_episodes)
    
    env.close()
    return avg_reward


def main():
    learning_rate = 0.01
    initial_epsilon = 0.99
    epsilon_decay = 0.995
    final_epsilon = 0.01
    discount_factor = 0.95
    batch_size = 64
    num_episodes = 100_000
    max_steps = 500
    save_interval = 1000  # Save model every 1000 episodes
    log_interval = 100    # Log every 100 episodes

    env = gym.make("CartPole-v1", render_mode="None")
    agent = CartPoleAgent(env, learning_rate, initial_epsilon, epsilon_decay, final_epsilon, discount_factor)

    print(f"Starting training with TensorBoard logging in: {agent.log_dir}")
    print("To view TensorBoard, run: tensorboard --logdir=runs")

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        episode_losses = []
        
        while not done:
            action = agent.get_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            
            # Fix: Use next_obs instead of obs for s2
            agent.replay.add(obs, action, reward, next_obs, done)
            obs = next_obs
            
            loss = agent.train_step(batch_size)
            if loss is not None:
                episode_losses.append(loss)
            
            agent.epsilon = max(agent.final_epsilon, agent.epsilon * agent.epsilon_decay)
        
        # Log episode metrics
        avg_episode_loss = np.mean(episode_losses) if episode_losses else None
        agent.log_episode(episode_reward, avg_episode_loss)
        
        # Print progress
        if episode % log_interval == 0:
            avg_reward = np.mean(agent.episode_rewards[-100:]) if len(agent.episode_rewards) >= 100 else np.mean(agent.episode_rewards)
            print(f"Episode {episode}: Reward={episode_reward:.1f}, Avg Reward (100)={avg_reward:.1f}, Epsilon={agent.epsilon:.4f}")
        
        # Save model periodically
        if episode % save_interval == 0 and episode > 0:
            agent.save_model()
    
    # Save final model
    agent.save_model()
    agent.close_logging()
    
    print("Training complete")
    print(f"Final model saved. TensorBoard logs available at: {agent.log_dir}")
    
    # Test the trained agent
    print("\nTesting trained agent...")
    test_agent(agent, env, num_episodes=100)

if __name__ == "__main__":
    main()