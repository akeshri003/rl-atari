# a3c.py
import os
import time
import math
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
from collections import deque

# ------------------------------
# Model: shared actor-critic net
# ------------------------------
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.policy = nn.Linear(128, action_dim)  # logits
        self.value  = nn.Linear(128, 1)

    def forward(self, x):
        z = self.body(x)
        logits = self.policy(z)
        v = self.value(z).squeeze(-1)
        return logits, v

# ------------------------------
# Shared Adam (works with share_memory)
# ------------------------------
class SharedAdam(torch.optim.Adam):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        # Move optimizer states to shared memory
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = torch.zeros(1).share_memory_()
                state['exp_avg'] = torch.zeros_like(p.data).share_memory_()
                state['exp_avg_sq'] = torch.zeros_like(p.data).share_memory_()

# ------------------------------
# Worker (one actor-learner thread)
# ------------------------------
def worker_proc(
    wid, env_id, global_net, optimizer, global_counter, T_max,
    t_max, gamma, entropy_beta, render, seed
):
    # Each worker has its own env and local net
    env = gym.make(env_id)
    if seed is not None:
        env.reset(seed=seed + wid)
        np.random.seed(seed + wid)
        torch.manual_seed(seed + wid)

    obs, _ = env.reset()
    obs = np.asarray(obs, dtype=np.float32)
    state_dim = obs.shape[0]
    if hasattr(env.action_space, "n"):
        action_dim = env.action_space.n
    else:
        raise ValueError("This minimal A3C expects a discrete action space.")

    local_net = ActorCritic(state_dim, action_dim)
    local_net.load_state_dict(global_net.state_dict())  # θ' ← θ

    done = False
    episode_reward = 0.0
    ep = 0

    while True:
        # Reset thread-specific accumulators: dθ ← 0, dθv ← 0 (implicitly via zero_grad)
        local_net.load_state_dict(global_net.state_dict())  # sync θ' = θ
        t_start = int(global_counter.value)
        logp_buf, v_buf, r_buf, s_buf, a_buf = [], [], [], [], []

        # Collect experience until terminal or t - t_start == t_max
        steps = 0
        while True:
            if render and wid == 0:
                env.render()

            s_buf.append(obs.copy())
            s_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            logits, v = local_net(s_t)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample().item()
            a_buf.append(a)
            logp = dist.log_prob(torch.tensor(a))
            logp_buf.append(logp.squeeze(0))
            v_buf.append(v.squeeze(0))

            next_obs, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            r_buf.append(float(r))
            obs = np.asarray(next_obs, dtype=np.float32)
            episode_reward += r
            steps += 1

            # Increase global shared counter T
            with global_counter.get_lock():
                global_counter.value += 1
                T_now = global_counter.value

            if done or steps == t_max or T_now >= T_max:
                break

        # Bootstrap R from last state if not terminal
        with torch.no_grad():
            if done:
                R = torch.tensor(0.0)
            else:
                s_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                _, v_next = local_net(s_t)
                R = v_next.squeeze(0)

        # Accumulate gradients wrt θ' and θ'_v (reverse through the rollout)
        policy_loss = 0.0
        value_loss  = 0.0
        for i in reversed(range(len(r_buf))):
            R = torch.tensor(r_buf[i]) + gamma * R  # R ← r_i + γ R
            advantage = R - v_buf[i]               # (R - V(s_i; θ'_v))

            # ∇_θ' log π(a_i|s_i; θ') * advantage
            policy_loss += -(logp_buf[i] * advantage.detach())

            # Critic: ∂ (R - V)^2 / ∂ θ'_v  -> MSE
            value_loss += F.mse_loss(v_buf[i], R.detach())

            # Optional: entropy bonus for exploration
            # Recompute logits to get entropy (cheap enough for t_max small)
            with torch.no_grad():
                s_t = torch.tensor(s_buf[i], dtype=torch.float32).unsqueeze(0)
            logits_i, _ = local_net(s_t)
            dist_i = torch.distributions.Categorical(logits=logits_i)
            ent = dist_i.entropy().mean()
            policy_loss += -entropy_beta * ent

        # Backprop to local net, then apply grads to global net (Hogwild)
        optimizer.zero_grad()
        (policy_loss + value_loss).backward()

        # Clip gradients for stability
        torch.nn.utils.clip_grad_norm_(local_net.parameters(), 40.0)

        # Push local grads to global and step
        for local_param, global_param in zip(local_net.parameters(), global_net.parameters()):
            if global_param.grad is None:
                global_param.grad = local_param.grad.clone()
            else:
                global_param.grad.copy_(local_param.grad)
        optimizer.step()

        # If episode ended, log and reset
        if done:
            ep += 1
            if wid == 0:
                print(f"[Worker {wid}] Episode {ep} | Reward: {episode_reward:.1f}")
            episode_reward = 0.0
            obs, _ = env.reset()
            obs = np.asarray(obs, dtype=np.float32)

        if T_now >= T_max:
            break

    env.close()

# ------------------------------
# Main launcher
# ------------------------------
def main():
    """
    Maps line-by-line to Algorithm S3:
      - global θ, θ_v, and counter T are shared across workers
      - each worker repeats: sync θ' ← θ; rollout up to t_max or terminal;
        compute R (bootstrapped); accumulate ∇ logπ * (R - V) and value MSE;
        apply asynchronous update to global θ, θ_v using SharedAdam.
    """
    env_id = os.environ.get("A3C_ENV", "CartPole-v1")  # Discrete env; you can try "LunarLander-v2" too
    n_workers = int(os.environ.get("A3C_WORKERS", "4"))
    T_max     = int(os.environ.get("A3C_TMAX", "200000"))  # total env steps across all workers
    t_max     = int(os.environ.get("A3C_ROLL", "5"))       # rollout length (n-step)
    gamma     = float(os.environ.get("A3C_GAMMA", "0.99"))
    entropy_beta = float(os.environ.get("A3C_ENTROPY", "0.01"))
    lr        = float(os.environ.get("A3C_LR", "1e-4"))
    seed      = 42
    render    = False

    # Probe env for dimensions
    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    state_dim = np.asarray(obs).shape[0]
    if not hasattr(env.action_space, "n"):
        raise ValueError("This minimal A3C expects a discrete action space.")
    action_dim = env.action_space.n
    env.close()

    # Global shared net & optimizer
    global_net = ActorCritic(state_dim, action_dim)
    global_net.share_memory()

    optimizer = SharedAdam(global_net.parameters(), lr=lr)

    # Global step counter
    global_counter = mp.Value('i', 0)

    # Spawn workers
    ctx = mp.get_context("spawn")
    procs = []
    for wid in range(n_workers):
        p = ctx.Process(
            target=worker_proc,
            args=(
                wid, env_id, global_net, optimizer, global_counter, T_max,
                t_max, gamma, entropy_beta, render, seed
            ),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()

    # After training, quick test run
    test_env = gym.make(env_id, render_mode=None)
    obs, _ = test_env.reset(seed=seed + 999)
    done = False
    total = 0.0
    while not done:
        s = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, _ = global_net(s)
        action = torch.argmax(logits, dim=-1).item()
        obs, r, term, trunc, _ = test_env.step(action)
        total += r
        done = term or trunc
    print(f"Test return (greedy): {total:.1f}")
    test_env.close()

if __name__ == "__main__":
    mp.freeze_support()  # for Windows
    main()
