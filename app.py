from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
import random
from collections import defaultdict
import json
import os
import sys

app = Flask(__name__)
CORS(app)

# ============================================================
# SAVE DIRECTORY — user's project folder on Windows laptop
# ============================================================
SAVE_DIR = r"C:\Users\Muneeb\Desktop\RLSEMPROJECTUPDATED"

# ============================================================
# ENVIRONMENT: 5x5 Maze with Obstacles
# ============================================================
class MazeEnv:
    def __init__(self):
        self.rows = 5
        self.cols = 5
        self.start = (0, 0)
        self.goal = (4, 4)
        self.obstacles = {(1, 1), (2, 2), (3, 1), (1, 3)}
        self.actions = [0, 1, 2, 3]
        self.action_names = ['Up', 'Down', 'Left', 'Right']
        self.state = self.start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        r, c = self.state
        if action == 0: nr, nc = r - 1, c
        elif action == 1: nr, nc = r + 1, c
        elif action == 2: nr, nc = r, c - 1
        else: nr, nc = r, c + 1

        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            nr, nc = r, c

        if (nr, nc) in self.obstacles:
            nr, nc = r, c
            reward = -5
        elif (nr, nc) == self.goal:
            reward = 10
        else:
            reward = -1

        self.state = (nr, nc)
        done = (self.state == self.goal)
        return self.state, reward, done


# ============================================================
# EPSILON-GREEDY
# ============================================================
def epsilon_greedy(Q, state, epsilon, n_actions=4):
    if random.random() < epsilon:
        return random.randint(0, n_actions - 1)
    q_vals = [Q[(state, a)] for a in range(n_actions)]
    max_q = max(q_vals)
    best_actions = [a for a in range(n_actions) if q_vals[a] == max_q]
    return random.choice(best_actions)


# ============================================================
# MONTE CARLO
# ============================================================
def monte_carlo(env, num_episodes=2000, gamma=0.99, epsilon_start=1.0,
                epsilon_end=0.01, epsilon_decay=0.998, max_steps=200):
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
# TD(0)
# ============================================================
def td0_control(env, num_episodes=2000, gamma=0.99, alpha=0.1,
                epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.998, max_steps=200):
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
            if done:
                td_target = reward
            else:
                td_target = reward + gamma * Q[(next_state, next_action)]
            Q[(state, action)] += alpha * (td_target - Q[(state, action)])
            state = next_state
            action = next_action
            if done:
                break
        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    return Q, episode_rewards, episode_steps


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def smooth(data, window=50):
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        smoothed.append(float(np.mean(data[start:i + 1])))
    return smoothed


def extract_policy(Q, env):
    policy = {}
    for r in range(env.rows):
        for c in range(env.cols):
            if (r, c) in env.obstacles or (r, c) == env.goal:
                continue
            q_vals = [Q[((r, c), a)] for a in range(4)]
            policy[f"{r},{c}"] = int(np.argmax(q_vals))
    return policy


def extract_value_function(Q, env):
    V = {}
    for r in range(env.rows):
        for c in range(env.cols):
            if (r, c) in env.obstacles:
                V[f"{r},{c}"] = None
            else:
                V[f"{r},{c}"] = float(max([Q[((r, c), a)] for a in range(4)]))
    return V


def get_optimal_path(Q, env):
    """Extract the optimal path from start to goal using greedy policy."""
    state = env.reset()
    path = [list(state)]
    visited = set()
    visited.add(state)
    for _ in range(50):
        q_vals = [Q[(state, a)] for a in range(4)]
        action = int(np.argmax(q_vals))
        next_state, _, done = env.step(action)
        path.append(list(next_state))
        if done:
            break
        if next_state in visited:
            break
        visited.add(next_state)
        state = next_state
    return path


# ============================================================
# ROUTES
# ============================================================
@app.route('/api/train', methods=['POST'])
def train():
    data = request.json or {}
    num_episodes = int(data.get('episodes', 500))
    method = data.get('method', 'mc')

    # Use different seeds so MC and TD produce distinct learning curves
    if method == 'mc':
        np.random.seed(42)
        random.seed(42)
    else:
        np.random.seed(7)
        random.seed(7)

    env = MazeEnv()

    if method == 'mc':
        Q, rewards, steps = monte_carlo(env, num_episodes=num_episodes)
    else:
        Q, rewards, steps = td0_control(env, num_episodes=num_episodes)

    policy = extract_policy(Q, env)
    value_fn = extract_value_function(Q, env)

    env2 = MazeEnv()
    env2.Q = Q
    # rebuild path using fresh env
    path = get_optimal_path(Q, env2)

    # Stats
    last_100_r = float(np.mean(rewards[-100:]))
    last_100_s = float(np.mean(steps[-100:]))
    convergence = next(
        (i for i in range(len(rewards)) if np.mean(rewards[max(0, i-50):i+1]) > 0),
        len(rewards)
    )

    # Build Q table as serializable
    q_table = {}
    for r in range(5):
        for c in range(5):
            q_table[f"{r},{c}"] = [float(Q[((r,c), a)]) for a in range(4)]

    return jsonify({
        'rewards': smooth(rewards, 20),
        'steps': smooth(steps, 20),
        'policy': policy,
        'value_fn': value_fn,
        'path': path,
        'q_table': q_table,
        'stats': {
            'avg_reward': round(last_100_r, 2),
            'avg_steps': round(last_100_s, 2),
            'convergence_episode': convergence,
            'episodes': num_episodes
        }
    })


@app.route('/api/save_plots', methods=['POST'])
def save_plots():
    """Save plots to the user's project folder."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        data = request.json or {}
        rewards_mc = data.get('rewards_mc', [])
        steps_mc = data.get('steps_mc', [])
        rewards_td = data.get('rewards_td', [])
        steps_td = data.get('steps_td', [])
        policy_mc = data.get('policy_mc', {})
        policy_td = data.get('policy_td', {})
        value_mc = data.get('value_mc', {})
        value_td = data.get('value_td', {})

        save_dir = data.get('save_dir', SAVE_DIR)
        os.makedirs(save_dir, exist_ok=True)

        env = MazeEnv()
        arrow_map = {0: '↑', 1: '↓', 2: '←', 3: '→'}
        obstacles = [(1,1),(2,2),(3,1),(1,3)]

        saved_files = []

        # Plot 1: Reward vs Episodes
        fig, ax = plt.subplots(figsize=(10, 5))
        if rewards_mc:
            ax.plot(rewards_mc, label='Monte Carlo', color='#2a3586', linewidth=2)
        if rewards_td:
            ax.plot(rewards_td, label='TD(0)', color='#e74c3c', linewidth=2)
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Total Reward (Smoothed)', fontsize=12)
        ax.set_title('Reward vs Episodes: Monte Carlo vs TD(0)', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p1 = os.path.join(save_dir, '01_reward_vs_episodes.png')
        plt.savefig(p1, dpi=150)
        plt.close()
        saved_files.append(p1)

        # Plot 2: Steps vs Episodes
        fig, ax = plt.subplots(figsize=(10, 5))
        if steps_mc:
            ax.plot(steps_mc, label='Monte Carlo', color='#2a3586', linewidth=2)
        if steps_td:
            ax.plot(steps_td, label='TD(0)', color='#e74c3c', linewidth=2)
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Steps per Episode (Smoothed)', fontsize=12)
        ax.set_title('Steps vs Episodes: Monte Carlo vs TD(0)', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p2 = os.path.join(save_dir, '02_steps_vs_episodes.png')
        plt.savefig(p2, dpi=150)
        plt.close()
        saved_files.append(p2)

        # Plot 3: Value Function Heatmaps
        def make_V_grid(value_dict):
            V = np.zeros((5, 5))
            for r in range(5):
                for c in range(5):
                    val = value_dict.get(f"{r},{c}")
                    V[r, c] = val if val is not None else np.nan
            return V

        if value_mc or value_td:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            pairs = []
            if value_mc: pairs.append((make_V_grid(value_mc), 'Monte Carlo'))
            if value_td: pairs.append((make_V_grid(value_td), 'TD(0)'))
            while len(pairs) < 2:
                pairs.append(pairs[0])

            for ax, (V, title) in zip(axes, pairs):
                masked = np.ma.array(V, mask=np.isnan(V))
                im = ax.imshow(masked, cmap='RdYlGn', interpolation='nearest')
                ax.set_title(f'Value Function — {title}', fontsize=13)
                for r in range(5):
                    for c in range(5):
                        val = value_mc.get(f"{r},{c}") if title == 'Monte Carlo' else value_td.get(f"{r},{c}")
                        if (r, c) in obstacles:
                            ax.text(c, r, 'X', ha='center', va='center', fontsize=16, fontweight='bold', color='black')
                        elif (r, c) == (4, 4):
                            ax.text(c, r, 'G', ha='center', va='center', fontsize=14, fontweight='bold', color='white')
                        elif (r, c) == (0, 0):
                            v = val if val is not None else 0
                            ax.text(c, r, f'S\n{v:.1f}', ha='center', va='center', fontsize=9, color='white')
                        elif val is not None:
                            ax.text(c, r, f'{val:.1f}', ha='center', va='center', fontsize=10)
                ax.set_xticks(range(5))
                ax.set_yticks(range(5))
                plt.colorbar(im, ax=ax, shrink=0.8)
            plt.tight_layout()
            p3 = os.path.join(save_dir, '03_value_functions.png')
            plt.savefig(p3, dpi=150)
            plt.close()
            saved_files.append(p3)

        # Plot 4: Policy arrows
        if policy_mc or policy_td:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            pairs2 = []
            if policy_mc: pairs2.append((policy_mc, 'Monte Carlo'))
            if policy_td: pairs2.append((policy_td, 'TD(0)'))
            while len(pairs2) < 2:
                pairs2.append(pairs2[0])
            for ax, (policy, title) in zip(axes, pairs2):
                grid = np.ones((5, 5, 3)) * 0.95
                for obs in obstacles:
                    grid[obs[0], obs[1]] = [0.3, 0.3, 0.3]
                grid[4, 4] = [0.2, 0.8, 0.2]
                grid[0, 0] = [0.5, 0.7, 1.0]
                ax.imshow(grid, interpolation='nearest')
                for r in range(5):
                    for c in range(5):
                        if (r, c) in obstacles:
                            ax.text(c, r, 'X', ha='center', va='center', fontsize=18, fontweight='bold', color='white')
                        elif (r, c) == (4, 4):
                            ax.text(c, r, 'G', ha='center', va='center', fontsize=16, fontweight='bold', color='white')
                        elif f"{r},{c}" in policy:
                            ax.text(c, r, arrow_map[policy[f"{r},{c}"]], ha='center', va='center', fontsize=22, color='#2a3586')
                for i in range(6):
                    ax.axhline(i - 0.5, color='black', linewidth=0.5)
                    ax.axvline(i - 0.5, color='black', linewidth=0.5)
                ax.set_title(f'Learned Policy — {title}', fontsize=13)
                ax.set_xticks(range(5))
                ax.set_yticks(range(5))
            plt.tight_layout()
            p4 = os.path.join(save_dir, '04_policies.png')
            plt.savefig(p4, dpi=150)
            plt.close()
            saved_files.append(p4)

        # Plot 5: Maze Layout
        fig, ax = plt.subplots(figsize=(6, 6))
        grid = np.ones((5, 5, 3))
        for obs in obstacles:
            grid[obs[0], obs[1]] = [0.2, 0.2, 0.2]
        grid[0, 0] = [0.2, 0.6, 1.0]
        grid[4, 4] = [0.2, 0.8, 0.2]
        ax.imshow(grid, interpolation='nearest')
        for r in range(5):
            for c in range(5):
                if (r, c) in obstacles:
                    ax.text(c, r, 'WALL', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
                elif (r, c) == (0, 0):
                    ax.text(c, r, 'START', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
                elif (r, c) == (4, 4):
                    ax.text(c, r, 'GOAL', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        for i in range(6):
            ax.axhline(i - 0.5, color='black', linewidth=1)
            ax.axvline(i - 0.5, color='black', linewidth=1)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_title('5x5 Maze Environment Layout', fontsize=14)
        plt.tight_layout()
        p5 = os.path.join(save_dir, '05_maze_layout.png')
        plt.savefig(p5, dpi=150)
        plt.close()
        saved_files.append(p5)

        return jsonify({'success': True, 'saved_to': save_dir, 'files': saved_files})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/maze_info', methods=['GET'])
def maze_info():
    env = MazeEnv()
    return jsonify({
        'rows': env.rows,
        'cols': env.cols,
        'start': list(env.start),
        'goal': list(env.goal),
        'obstacles': [list(o) for o in env.obstacles],
        'actions': env.action_names
    })


if __name__ == '__main__':
    print("=" * 50)
    print("  RL Maze Visualizer Backend")
    print("  http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)