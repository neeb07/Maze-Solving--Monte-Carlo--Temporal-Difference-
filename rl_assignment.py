import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
from collections import defaultdict
import os

# ============================================================
# ENVIRONMENT: 5x5 Maze with Obstacles
# ============================================================
class MazeEnv:
    """
    5x5 Grid Maze with Obstacles
    - Start: (0,0) top-left
    - Goal: (4,4) bottom-right
    - Obstacles: (1,1), (2,2), (3,1), (1,3)
    - Reward: +10 for reaching goal, -1 per step, -5 for hitting obstacle (bounce back)
    - Actions: 0=Up, 1=Down, 2=Left, 3=Right
    """
    def __init__(self):
        self.rows = 5
        self.cols = 5
        self.start = (0, 0)
        self.goal = (4, 4)
        self.obstacles = {(1, 1), (2, 2), (3, 1), (1, 3)}
        self.actions = [0, 1, 2, 3]  # Up, Down, Left, Right
        self.action_names = ['Up', 'Down', 'Left', 'Right']
        self.state = self.start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        r, c = self.state
        if action == 0: nr, nc = r - 1, c      # Up
        elif action == 1: nr, nc = r + 1, c    # Down
        elif action == 2: nr, nc = r, c - 1    # Left
        else: nr, nc = r, c + 1                # Right

        # Check boundaries
        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            nr, nc = r, c  # Stay in place

        # Check obstacles
        if (nr, nc) in self.obstacles:
            nr, nc = r, c  # Bounce back
            reward = -5
        elif (nr, nc) == self.goal:
            reward = 10
        else:
            reward = -1

        self.state = (nr, nc)
        done = (self.state == self.goal)
        return self.state, reward, done

    def get_valid_actions(self, state=None):
        return self.actions


# ============================================================
# EPSILON-GREEDY POLICY
# ============================================================
def epsilon_greedy(Q, state, epsilon, n_actions=4):
    if random.random() < epsilon:
        return random.randint(0, n_actions - 1)
    else:
        q_vals = [Q[(state, a)] for a in range(n_actions)]
        max_q = max(q_vals)
        best_actions = [a for a in range(n_actions) if q_vals[a] == max_q]
        return random.choice(best_actions)


# ============================================================
# MONTE CARLO (FIRST-VISIT) CONTROL
# ============================================================
def monte_carlo(env, num_episodes=2000, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.998, max_steps=200):
    Q = defaultdict(float)
    returns = defaultdict(list)
    episode_rewards = []
    episode_steps = []
    epsilon = epsilon_start

    for ep in range(num_episodes):
        episode = []
        state = env.reset()
        total_reward = 0
        steps = 0

        # Generate episode
        for _ in range(max_steps):
            action = epsilon_greedy(Q, state, epsilon)
            next_state, reward, done = env.step(action)
            episode.append((state, action, reward))
            total_reward += reward
            steps += 1
            state = next_state
            if done:
                break

        episode_rewards.append(total_reward)
        episode_steps.append(steps)

        # First-visit MC update
        G = 0
        visited = set()
        for t in reversed(range(len(episode))):
            s, a, r = episode[t]
            G = gamma * G + r
            if (s, a) not in visited:
                visited.add((s, a))
                returns[(s, a)].append(G)
                Q[(s, a)] = np.mean(returns[(s, a)])

        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    return Q, episode_rewards, episode_steps


# ============================================================
# TD(0) (SARSA-STYLE ONE-STEP TD CONTROL)
# ============================================================
def td0_control(env, num_episodes=2000, gamma=0.99, alpha=0.1, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.998, max_steps=200):
    Q = defaultdict(float)
    episode_rewards = []
    episode_steps = []
    epsilon = epsilon_start

    for ep in range(num_episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon)
        total_reward = 0
        steps = 0

        for _ in range(max_steps):
            next_state, reward, done = env.step(action)
            next_action = epsilon_greedy(Q, next_state, epsilon)
            total_reward += reward
            steps += 1

            # TD(0) update: Q(s,a) += alpha * [r + gamma*Q(s',a') - Q(s,a)]
            if done:
                td_target = reward
            else:
                td_target = reward + gamma * Q[(next_state, next_action)]
            td_error = td_target - Q[(state, action)]
            Q[(state, action)] += alpha * td_error

            state = next_state
            action = next_action
            if done:
                break

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    return Q, episode_rewards, episode_steps


# ============================================================
# NEURAL NETWORK APPROXIMATION (FROM SCRATCH - NO PYTORCH)
# ============================================================
class NeuralNetworkQ:
    """Simple 2-layer neural network for Q-value approximation."""
    def __init__(self, input_size=6, hidden_size=32, output_size=1, lr=0.001):
        self.lr = lr
        # Xavier initialization
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_deriv(self, x):
        return (x > 0).astype(float)

    def encode_state_action(self, state, action):
        """One-hot encode state (row, col normalized) + action one-hot."""
        r, c = state
        # Normalize row/col to [0,1]
        features = np.array([r / 4.0, c / 4.0])
        action_oh = np.zeros(4)
        action_oh[action] = 1.0
        return np.concatenate([features, action_oh]).reshape(1, -1)

    def forward(self, x):
        self.z1 = x @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        return self.z2

    def predict(self, state, action):
        x = self.encode_state_action(state, action)
        return self.forward(x)[0, 0]

    def update(self, state, action, target):
        x = self.encode_state_action(state, action)
        pred = self.forward(x)
        loss = pred[0, 0] - target  # dL/dpred for MSE

        # Backprop
        dz2 = loss * np.ones_like(self.z2)
        dW2 = self.a1.T @ dz2
        db2 = dz2
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.relu_deriv(self.z1)
        dW1 = x.T @ dz1
        db1 = dz1

        # Gradient descent
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

        return loss ** 2


def nn_epsilon_greedy(nn, state, epsilon, n_actions=4):
    if random.random() < epsilon:
        return random.randint(0, n_actions - 1)
    else:
        q_vals = [nn.predict(state, a) for a in range(n_actions)]
        return int(np.argmax(q_vals))


def td0_neural_network(env, num_episodes=2000, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.998, max_steps=200):
    nn = NeuralNetworkQ(input_size=6, hidden_size=64, output_size=1, lr=0.0005)
    episode_rewards = []
    episode_steps = []
    epsilon = epsilon_start

    for ep in range(num_episodes):
        state = env.reset()
        action = nn_epsilon_greedy(nn, state, epsilon)
        total_reward = 0
        steps = 0

        for _ in range(max_steps):
            next_state, reward, done = env.step(action)
            next_action = nn_epsilon_greedy(nn, next_state, epsilon)
            total_reward += reward
            steps += 1

            # TD target
            if done:
                td_target = reward
            else:
                td_target = reward + gamma * nn.predict(next_state, next_action)

            nn.update(state, action, td_target)

            state = next_state
            action = next_action
            if done:
                break

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    return nn, episode_rewards, episode_steps


def mc_neural_network(env, num_episodes=2000, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995, max_steps=200):
    nn = NeuralNetworkQ(input_size=6, hidden_size=64, output_size=1, lr=0.001)
    episode_rewards = []
    episode_steps = []
    epsilon = epsilon_start

    for ep in range(num_episodes):
        episode = []
        state = env.reset()
        total_reward = 0
        steps = 0

        for _ in range(max_steps):
            action = nn_epsilon_greedy(nn, state, epsilon)
            next_state, reward, done = env.step(action)
            episode.append((state, action, reward))
            total_reward += reward
            steps += 1
            state = next_state
            if done:
                break

        episode_rewards.append(total_reward)
        episode_steps.append(steps)

        # MC update with NN
        G = 0
        for t in reversed(range(len(episode))):
            s, a, r = episode[t]
            G = gamma * G + r
            nn.update(s, a, G)

        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    return nn, episode_rewards, episode_steps


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def smooth(data, window=50):
    """Moving average smoothing."""
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(data[start:i + 1]))
    return smoothed


def extract_policy(Q, env):
    """Extract greedy policy from Q-values."""
    policy = {}
    for r in range(env.rows):
        for c in range(env.cols):
            if (r, c) in env.obstacles or (r, c) == env.goal:
                continue
            q_vals = [Q[((r, c), a)] for a in range(4)]
            policy[(r, c)] = np.argmax(q_vals)
    return policy


def extract_value_function(Q, env):
    """Extract V(s) = max_a Q(s,a)."""
    V = np.zeros((env.rows, env.cols))
    for r in range(env.rows):
        for c in range(env.cols):
            if (r, c) in env.obstacles:
                V[r, c] = np.nan
            else:
                V[r, c] = max([Q[((r, c), a)] for a in range(4)])
    return V


# ============================================================
# RUN EXPERIMENTS
# ============================================================
print("=" * 60)
print("REINFORCEMENT LEARNING ASSIGNMENT 03")
print("Monte Carlo vs TD(0) on 5x5 Maze with Obstacles")
print("=" * 60)

np.random.seed(42)
random.seed(42)

env = MazeEnv()
NUM_EPISODES = 2000

print("\n[1/4] Running Monte Carlo (First-Visit)...")
Q_mc, rewards_mc, steps_mc = monte_carlo(env, num_episodes=NUM_EPISODES)

print("[2/4] Running TD(0) Control...")
np.random.seed(42)
random.seed(42)
Q_td, rewards_td, steps_td = td0_control(env, num_episodes=NUM_EPISODES)

print("[3/4] Running MC with Neural Network...")
np.random.seed(42)
random.seed(42)
nn_mc, rewards_mc_nn, steps_mc_nn = mc_neural_network(env, num_episodes=NUM_EPISODES)

print("[4/4] Running TD(0) with Neural Network...")
np.random.seed(42)
random.seed(42)
nn_td, rewards_td_nn, steps_td_nn = td0_neural_network(env, num_episodes=NUM_EPISODES)

print("\nAll experiments complete!")

# ============================================================
# GENERATE PLOTS
# ============================================================
os.makedirs('\pics', exist_ok=True)

# --- Plot 1: Reward vs Episodes (MC vs TD0 tabular) ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(smooth(rewards_mc, 50), label='Monte Carlo', color='#2a3586', linewidth=2)
ax.plot(smooth(rewards_td, 50), label='TD(0)', color='#e74c3c', linewidth=2)
ax.set_xlabel('Episode', fontsize=12)
ax.set_ylabel('Total Reward (Smoothed)', fontsize=12)
ax.set_title('Reward vs Episodes: Monte Carlo vs TD(0) — Tabular', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'C:\Users\Muneeb\Desktop\RLSEMPROJECTUPDATED\01_reward_vs_episodes_tabular.png', dpi=150)

plt.close()

# --- Plot 2: Steps vs Episodes (MC vs TD0 tabular) ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(smooth(steps_mc, 50), label='Monte Carlo', color='#2a3586', linewidth=2)
ax.plot(smooth(steps_td, 50), label='TD(0)', color='#e74c3c', linewidth=2)
ax.set_xlabel('Episode', fontsize=12)
ax.set_ylabel('Steps per Episode (Smoothed)', fontsize=12)
ax.set_title('Steps vs Episodes: Monte Carlo vs TD(0) — Tabular', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'C:\Users\Muneeb\Desktop\RLSEMPROJECTUPDATED\02_steps_vs_episodes_tabular.png', dpi=150)
plt.close()

# --- Plot 3: NN Reward vs Episodes ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(smooth(rewards_mc_nn, 50), label='MC + Neural Network', color='#2a3586', linewidth=2, linestyle='--')
ax.plot(smooth(rewards_td_nn, 50), label='TD(0) + Neural Network', color='#e74c3c', linewidth=2, linestyle='--')
ax.set_xlabel('Episode', fontsize=12)
ax.set_ylabel('Total Reward (Smoothed)', fontsize=12)
ax.set_title('Reward vs Episodes: Neural Network Approximation', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'C:\Users\Muneeb\Desktop\RLSEMPROJECTUPDATED\03_reward_vs_episodes_nn.png', dpi=150)
plt.close()

# --- Plot 4: All 4 methods comparison ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(smooth(rewards_mc, 50), label='MC (Tabular)', color='#2a3586', linewidth=2)
ax.plot(smooth(rewards_td, 50), label='TD(0) (Tabular)', color='#e74c3c', linewidth=2)
ax.plot(smooth(rewards_mc_nn, 50), label='MC (NN)', color='#2a3586', linewidth=2, linestyle='--')
ax.plot(smooth(rewards_td_nn, 50), label='TD(0) (NN)', color='#e74c3c', linewidth=2, linestyle='--')
ax.set_xlabel('Episode', fontsize=12)
ax.set_ylabel('Total Reward (Smoothed)', fontsize=12)
ax.set_title('Comprehensive Comparison: All Methods', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'C:\Users\Muneeb\Desktop\RLSEMPROJECTUPDATED\04_all_methods_comparison.png', dpi=150)
plt.close()

# --- Plot 5: Value Function Heatmaps ---
V_mc = extract_value_function(Q_mc, env)
V_td = extract_value_function(Q_td, env)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, V, title in zip(axes, [V_mc, V_td], ['Monte Carlo', 'TD(0)']):
    masked = np.ma.array(V, mask=np.isnan(V))
    im = ax.imshow(masked, cmap='RdYlGn', interpolation='nearest')
    ax.set_title(f'Value Function — {title}', fontsize=13)
    for r in range(5):
        for c in range(5):
            if (r, c) in env.obstacles:
                ax.text(c, r, 'X', ha='center', va='center', fontsize=16, fontweight='bold', color='black')
            elif (r, c) == env.goal:
                ax.text(c, r, 'G', ha='center', va='center', fontsize=14, fontweight='bold', color='white')
            elif (r, c) == env.start:
                ax.text(c, r, f'S\n{V[r,c]:.1f}', ha='center', va='center', fontsize=9, color='white')
            else:
                ax.text(c, r, f'{V[r,c]:.1f}', ha='center', va='center', fontsize=10)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()
plt.savefig(r'C:\Users\Muneeb\Desktop\RLSEMPROJECTUPDATED\05_value_functions.png', dpi=150)

plt.close()

# --- Plot 6: Maze Layout ---
fig, ax = plt.subplots(figsize=(6, 6))
grid = np.ones((5, 5, 3))  # White
for obs in env.obstacles:
    grid[obs[0], obs[1]] = [0.2, 0.2, 0.2]  # Dark gray for obstacles
grid[0, 0] = [0.2, 0.6, 1.0]  # Blue for start
grid[4, 4] = [0.2, 0.8, 0.2]  # Green for goal

ax.imshow(grid, interpolation='nearest')
for r in range(5):
    for c in range(5):
        if (r, c) in env.obstacles:
            ax.text(c, r, 'WALL', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        elif (r, c) == (0, 0):
            ax.text(c, r, 'START', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        elif (r, c) == (4, 4):
            ax.text(c, r, 'GOAL', ha='center', va='center', fontsize=10, fontweight='bold', color='white')

# Grid lines
for i in range(6):
    ax.axhline(i - 0.5, color='black', linewidth=1)
    ax.axvline(i - 0.5, color='black', linewidth=1)
ax.set_xticks(range(5))
ax.set_yticks(range(5))
ax.set_title('5x5 Maze Environment Layout', fontsize=14)
plt.tight_layout()
plt.savefig(r'C:\Users\Muneeb\Desktop\RLSEMPROJECTUPDATED\06_maze_layout.png', dpi=150)

plt.close()

# --- Plot 7: Optimal Policy Arrows ---
policy_mc = extract_policy(Q_mc, env)
policy_td = extract_policy(Q_td, env)
arrow_map = {0: '↑', 1: '↓', 2: '←', 3: '→'}

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, policy, title in zip(axes, [policy_mc, policy_td], ['Monte Carlo', 'TD(0)']):
    grid = np.ones((5, 5, 3)) * 0.95
    for obs in env.obstacles:
        grid[obs[0], obs[1]] = [0.3, 0.3, 0.3]
    grid[4, 4] = [0.2, 0.8, 0.2]
    grid[0, 0] = [0.5, 0.7, 1.0]

    ax.imshow(grid, interpolation='nearest')
    for r in range(5):
        for c in range(5):
            if (r, c) in env.obstacles:
                ax.text(c, r, 'X', ha='center', va='center', fontsize=18, fontweight='bold', color='white')
            elif (r, c) == env.goal:
                ax.text(c, r, 'G', ha='center', va='center', fontsize=16, fontweight='bold', color='white')
            elif (r, c) in policy:
                ax.text(c, r, arrow_map[policy[(r, c)]], ha='center', va='center', fontsize=22, color='#2a3586')

    for i in range(6):
        ax.axhline(i - 0.5, color='black', linewidth=0.5)
        ax.axvline(i - 0.5, color='black', linewidth=0.5)
    ax.set_title(f'Learned Policy — {title}', fontsize=13)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
plt.tight_layout()
plt.savefig(r'C:\Users\Muneeb\Desktop\RLSEMPROJECTUPDATED\07_policies.png.png', dpi=150)
plt.close()

print("\nAll plots saved")

# ============================================================
# PRINT COMPARISON TABLE
# ============================================================
def stats(rewards, steps):
    last_100_r = np.mean(rewards[-100:])
    last_100_s = np.mean(steps[-100:])
    convergence = next((i for i in range(len(rewards)) if np.mean(rewards[max(0,i-50):i+1]) > 0), len(rewards))
    return last_100_r, last_100_s, convergence

mc_r, mc_s, mc_conv = stats(rewards_mc, steps_mc)
td_r, td_s, td_conv = stats(rewards_td, steps_td)
mc_nn_r, mc_nn_s, mc_nn_conv = stats(rewards_mc_nn, steps_mc_nn)
td_nn_r, td_nn_s, td_nn_conv = stats(rewards_td_nn, steps_td_nn)

print("\n" + "=" * 70)
print(f"{'Method':<25} {'Avg Reward':>12} {'Avg Steps':>12} {'Conv. Episode':>15}")
print("=" * 70)
print(f"{'MC (Tabular)':<25} {mc_r:>12.2f} {mc_s:>12.2f} {mc_conv:>15d}")
print(f"{'TD(0) (Tabular)':<25} {td_r:>12.2f} {td_s:>12.2f} {td_conv:>15d}")
print(f"{'MC (Neural Net)':<25} {mc_nn_r:>12.2f} {mc_nn_s:>12.2f} {mc_nn_conv:>15d}")
print(f"{'TD(0) (Neural Net)':<25} {td_nn_r:>12.2f} {td_nn_s:>12.2f} {td_nn_conv:>15d}")
print("=" * 70)

# Save stats for PDF
with open('/home/claude/stats.txt', 'w') as f:
    f.write(f"MC_TAB|{mc_r:.2f}|{mc_s:.2f}|{mc_conv}\n")
    f.write(f"TD_TAB|{td_r:.2f}|{td_s:.2f}|{td_conv}\n")
    f.write(f"MC_NN|{mc_nn_r:.2f}|{mc_nn_s:.2f}|{mc_nn_conv}\n")
    f.write(f"TD_NN|{td_nn_r:.2f}|{td_nn_s:.2f}|{td_nn_conv}\n")

print("\nDone! Run generate_pdf.py next.")
