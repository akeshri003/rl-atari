from tqdm import tqdm
import gymnasium as gym
import numpy as np
from collections import defaultdict

class BlackjackAgent:
    def __init__(
        self,
        env: gym.Env,
        learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        discount_factor: float = 0.95,
    ):
        self.env = env

        self.q_values = defaultdict(lambda : np.zeros(env.action_space.n))

        self.lr = learning_rate
        self.discount_factor = discount_factor

        # Exploration params
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        self.training_error = []


    def get_action(
            self,
            obs: tuple[int, int, bool],
        ) -> int:
        
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        
        else:
            return int(np.argmax(self.q_values[obs]))



    def update(
        self,
        obs: tuple[int, int, bool],
        action: int,
        reward: float,
        terminated: bool,
        next_obs: tuple[int, int, bool],
    ):
        """
        Update Q-values using temporal difference learning (Q-learning).
        
        This method implements the Q-learning update rule:
        Q(s,a) = Q(s,a) + α[r + γ * max_a' Q(s',a') - Q(s,a)]
        
        Parameters:
        -----------
        obs : tuple[int, int, bool]
            Current observation (player_sum, dealer_card, usable_ace)
        action : int
            Action taken (0=stick, 1=hit)
        reward : float
            Reward received from taking the action
        terminated : bool
            Whether the episode has terminated
        next_obs : tuple[int, int, bool]
            Next observation after taking the action
            
        Returns:
        --------
        None
            Updates the Q-values in-place and stores training error
        """
        future_q_value = (not terminated) * np.max(self.q_values[next_obs])

        target = reward + self.discount_factor * future_q_value

        temporal_difference = target - self.q_values[obs][action]

        self.q_values[obs][action] = (self.q_values[obs][action] + self.lr * temporal_difference)

        self.training_error.append(temporal_difference)

    
    def decay_epsilon(self):
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)



# Test the trained agent
def test_agent(agent, env, num_episodes=1000):
    """Test agent performance without learning or exploration."""
    total_rewards = []

    # Temporarily disable exploration for testing
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Pure exploitation

    for _ in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.get_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)

    # Restore original epsilon
    agent.epsilon = old_epsilon

    win_rate = np.mean(np.array(total_rewards) > 0)
    average_reward = np.mean(total_rewards)

    print(f"Test Results over {num_episodes} episodes:")
    print(f"Win Rate: {win_rate:.1%}")
    print(f"Average Reward: {average_reward:.3f}")
    print(f"Standard Deviation: {np.std(total_rewards):.3f}")



def main():
    learning_rate  = 0.01
    n_episodes = 100_000        # Number of hands to practice
    start_epsilon = 1.0         # Start with 100% random actions
    epsilon_decay = start_epsilon / (n_episodes / 2)  # Reduce exploration over time
    final_epsilon = 0.1         # Always keep some exploration

    env = gym.make("Blackjack-v1", sab = False)
    env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)

    agent = BlackjackAgent(
        env=env,
        learning_rate=learning_rate,
        initial_epsilon=start_epsilon,
        epsilon_decay=epsilon_decay,
        final_epsilon=final_epsilon,
    )

    for episode in tqdm(range(n_episodes)):
        obs, info = env.reset()
        done = False

        while not done:
            action = agent.get_action(obs)

            next_obs, reward, terminated, truncated, info = env.step(action)

            agent.update(obs, action, reward, terminated, next_obs)

            done = terminated or truncated
            obs = next_obs

        agent.decay_epsilon()

    
    # Test your agent
    test_agent(agent, env)




if __name__ == "__main__":
    main()




        

