#  Federated Deep Q-Learning for Interference Mitigation in CAVs

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from copy import deepcopy
import warnings
warnings.filterwarnings('ignore')



## Configuration Classes

@dataclass
class HyperParameters:
    """Hyperparameters for training"""
    num_episodes: int = 2000
    max_steps: int = 100
    update_target_every: int = 20
    learning_rate: float = 0.001
    discount_factor: float = 0.95
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.1
    delta: float = 0.5
    buffer_size: int = 10000
    batch_size: int = 64
    window_size: int = 10


@dataclass
class EnvironmentConfig:
    """Environment configuration"""
    p_noise_dbm: float = -100
    num_interferers: int = 10
    transmit_power_range: List[float] = field(default_factory=lambda: [-2, -1, 0, 1, 2])
    beamforming_angle_range: List[float] = field(default_factory=lambda: [-10, -5, 0, 5, 10])
    bandwidth_hz: float = 10e6
    velocity: float = 10
    time_step: float = 0.1
    area_size: float = 100
    vehicle_height: float = 1.5


@dataclass
class FederatedConfig:
    """Federated Learning configuration"""
    num_cavs: int = 10
    local_epochs: int = 1  # Single episode per local round for fair comparison
    aggregation_frequency: int = 1  # Aggregate after every local epoch
    participation_rate: float = 1.0
    use_momentum: bool = True
    momentum_beta: float = 0.9
    personalization_weight: float = 0.0  # 0 = pure FedAvg, 1 = fully local


## Neural Network

class QNetwork:
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 24):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        self.W1 = 0.1 * np.random.randn(state_dim, hidden_dim)
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = 0.1 * np.random.randn(hidden_dim, action_dim)
        self.b2 = np.zeros((1, action_dim))
        
    def forward(self, state: np.ndarray) -> np.ndarray:
        if state.ndim == 1:
            state = state.reshape(1, -1)
        self.hidden = np.tanh(state @ self.W1 + self.b1)
        return self.hidden @ self.W2 + self.b2
    
    def get_weights(self) -> Dict[str, np.ndarray]:
        return {'W1': self.W1.copy(), 'b1': self.b1.copy(),
                'W2': self.W2.copy(), 'b2': self.b2.copy()}
    
    def set_weights(self, weights: Dict[str, np.ndarray]):
        self.W1 = weights['W1'].copy()
        self.b1 = weights['b1'].copy()
        self.W2 = weights['W2'].copy()
        self.b2 = weights['b2'].copy()
    
    def copy_from(self, other: 'QNetwork'):
        self.set_weights(other.get_weights())


## Replay Buffer

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray):
        self.buffer.append((state.copy(), action, reward, next_state.copy()))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states = np.array([self.buffer[i][0] for i in indices])
        actions = np.array([self.buffer[i][1] for i in indices])
        rewards = np.array([self.buffer[i][2] for i in indices])
        next_states = np.array([self.buffer[i][3] for i in indices])
        return states, actions, rewards, next_states
    
    def __len__(self) -> int:
        return len(self.buffer)


## CAV Environment

class CAVEnvironment:
    def __init__(self, config: EnvironmentConfig, cav_id: int = 0):
        self.config = config
        self.cav_id = cav_id
        self.p_noise_linear = 10 ** (config.p_noise_dbm / 10)
        
        self.actions = []
        for power in config.transmit_power_range:
            for angle in config.beamforming_angle_range:
                self.actions.append((power, angle))
        self.num_actions = len(self.actions)
        self.state_dim = 5
        
        # Each CAV has slightly different characteristics (heterogeneity)
        self.interference_factor = 1.0 + 0.1 * (cav_id - 2)  # Varies by CAV
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        sinr = 5 + 5 * np.random.rand()
        interference = -100 + 20 * np.random.rand()
        x = np.random.randint(0, int(self.config.area_size) + 1)
        y = np.random.randint(0, int(self.config.area_size) + 1)
        z = self.config.vehicle_height
        
        self.state = np.array([sinr, interference, x, y, z])
        self.transmit_power = 0.0
        self.beamforming_angle = 0.0
        return self.state.copy()
    
    def step(self, action_idx: int) -> Tuple[np.ndarray, float, bool, dict]:
        power_adjust, angle_adjust = self.actions[action_idx]
        self.transmit_power += power_adjust
        self.beamforming_angle += angle_adjust
        
        position = self.state[2:5]
        distance = np.linalg.norm(position[:2])
        
        channel_gain = (60 - 20 * np.log10(max(1, distance))) / 10
        beamforming = np.cos(np.radians(self.beamforming_angle))
        signal_power = (10 ** (self.transmit_power / 10)) * (abs(channel_gain * beamforming) ** 2)
        
        # Interference with CAV-specific variation
        interference = 0.0
        for _ in range(self.config.num_interferers):
            interferer_pos = np.random.randint(0, int(self.config.area_size) + 1, size=2)
            interferer_distance = np.linalg.norm(position[:2] - interferer_pos)
            interferer_power = -2 + 4 * np.random.rand()
            interferer_angle = np.random.rand() * 360
            
            interferer_channel_gain = (30 - 20 * np.log10(max(1, interferer_distance))) / 10
            interferer_beamforming = np.cos(np.radians(interferer_angle))
            
            interference += self.interference_factor * (10 ** (interferer_power / 10)) * \
                           (abs(interferer_channel_gain * interferer_beamforming) ** 2)
        
        signal_power_dbm = 10 * np.log10(max(1e-20, signal_power))
        interference_dbm = 10 * np.log10(self.p_noise_linear + interference)
        next_sinr = np.clip(signal_power_dbm - interference_dbm, 0, 30)
        
        # Motion model
        heading = np.arctan2(position[1], position[0])
        next_x = np.clip(position[0] + self.config.velocity * self.config.time_step * np.cos(heading), 
                        0, self.config.area_size)
        next_y = np.clip(position[1] + self.config.velocity * self.config.time_step * np.sin(heading), 
                        0, self.config.area_size)
        next_z = position[2]
        
        next_state = np.array([next_sinr, interference, next_x, next_y, next_z])
        
        # Reward
        current_sinr = self.state[0]
        sinr_improvement = next_sinr - current_sinr
        sinr_reward = 10 * sinr_improvement if next_sinr > 10 else sinr_improvement
        
        latency = 1.0 / (1.0 + np.exp(-0.1 * (30 - next_sinr)))
        latency_penalty = -5 * latency if latency > 0.5 else 0
        
        reward = sinr_reward + latency_penalty
        
        self.state = next_state
        done = False
        info = {'sinr': next_sinr, 'interference': interference, 'latency': latency}
        
        return next_state, reward, done, info


# =============================================================================
## DQL Agent
# =============================================================================

class DQLAgent:
    def __init__(self, state_dim: int, action_dim: int, params: HyperParameters):
        self.q_network = QNetwork(state_dim, action_dim)
        self.target_network = QNetwork(state_dim, action_dim)
        self.target_network.copy_from(self.q_network)
        
        self.buffer = ReplayBuffer(params.buffer_size)
        self.params = params
        self.epsilon = params.epsilon_start
        self.action_dim = action_dim
        
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        q_values = self.q_network.forward(state)
        return np.argmax(q_values[0])
    
    def update_epsilon(self):
        self.epsilon = max(self.params.epsilon_min, 
                          self.epsilon * self.params.epsilon_decay)
    
    def train_step(self) -> float:
        if len(self.buffer) < self.params.batch_size:
            return 0.0
        
        states, actions, rewards, next_states = self.buffer.sample(self.params.batch_size)
        
        # Forward pass
        current_q = self.q_network.forward(states)
        next_q = self.target_network.forward(next_states)
        
        # Compute targets
        targets = current_q.copy()
        for i in range(len(actions)):
            targets[i, actions[i]] = rewards[i] + self.params.discount_factor * np.max(next_q[i])
        
        # Backward pass (gradient descent)
        loss = 0.0
        for i in range(len(states)):
            state = states[i].reshape(1, -1)
            
            # Forward
            hidden = np.tanh(state @ self.q_network.W1 + self.q_network.b1)
            output = hidden @ self.q_network.W2 + self.q_network.b2
            
            # Loss
            error = output - targets[i].reshape(1, -1)
            loss += np.sum(error ** 2)
            
            # Gradients
            dW2 = hidden.T @ error
            db2 = error
            dhidden = error @ self.q_network.W2.T
            dhidden_input = dhidden * (1 - hidden ** 2)
            dW1 = state.T @ dhidden_input
            db1 = dhidden_input
            
            # Update
            lr = self.params.learning_rate
            self.q_network.W2 -= lr * dW2
            self.q_network.b2 -= lr * db2
            self.q_network.W1 -= lr * dW1
            self.q_network.b1 -= lr * db1
        
        return loss / len(states)
    
    def update_target_network(self):
        self.target_network.copy_from(self.q_network)


## Training Functions

def train_centralized_dql(params: HyperParameters, env_config: EnvironmentConfig) -> Dict:
    """Train centralized DQL"""
    print("\nTraining Centralized DQL...")
    
    env = CAVEnvironment(env_config)
    agent = DQLAgent(env.state_dim, env.num_actions, params)
    
    metrics = {
        'sinr': [], 'throughput': [], 'latency': [],
        'cumulative_reward': [], 'loss': []
    }
    
    for episode in range(params.num_episodes):
        state = env.reset()
        total_reward = 0
        episode_sinr = []
        episode_throughput = []
        episode_latency = []
        
        for step in range(params.max_steps):
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            
            agent.buffer.push(state, action, reward, next_state)
            loss = agent.train_step()
            
            total_reward += reward
            episode_sinr.append(info['sinr'])
            
            throughput = env.config.bandwidth_hz * np.log2(1 + 10 ** (info['sinr'] / 10))
            episode_throughput.append(throughput)
            episode_latency.append(info['latency'])
            
            state = next_state
            
            if done:
                break
        
        agent.update_epsilon()
        
        if (episode + 1) % params.update_target_every == 0:
            agent.update_target_network()
        
        metrics['sinr'].append(np.mean(episode_sinr))
        metrics['throughput'].append(np.mean(episode_throughput))
        metrics['latency'].append(np.mean(episode_latency))
        metrics['cumulative_reward'].append(total_reward)
        metrics['loss'].append(loss if loss > 0 else metrics['loss'][-1] if metrics['loss'] else 0)
        
        if (episode + 1) % 200 == 0:
            print(f"Episode {episode+1}/{params.num_episodes}, "
                  f"Avg SINR: {metrics['sinr'][-1]:.2f} dB, "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    return metrics


def train_federated_dql_improved(params: HyperParameters, env_config: EnvironmentConfig,
                                 fed_config: FederatedConfig) -> Dict:
    """Train federated DQL with improvements"""
    print(f"\nTraining Federated DQL with {fed_config.num_cavs} CAVs...")
    
    # Initialize CAVs
    cavs = []
    for i in range(fed_config.num_cavs):
        env = CAVEnvironment(env_config, cav_id=i)
        agent = DQLAgent(env.state_dim, env.num_actions, params)
        cavs.append({'env': env, 'agent': agent})
    
    # Global metrics
    global_metrics = {
        'sinr': [], 'throughput': [], 'latency': [],
        'cumulative_reward': [], 'loss': []
    }
    
    # Momentum buffer for federated averaging
    momentum_buffer = None
    
    for episode in range(params.num_episodes):
        episode_metrics = {key: [] for key in global_metrics.keys()}
        
        # Local training
        for cav in cavs:
            state = cav['env'].reset()
            total_reward = 0
            ep_sinr, ep_throughput, ep_latency = [], [], []
            
            for step in range(params.max_steps):
                action = cav['agent'].select_action(state)
                next_state, reward, done, info = cav['env'].step(action)
                
                cav['agent'].buffer.push(state, action, reward, next_state)
                loss = cav['agent'].train_step()
                
                total_reward += reward
                ep_sinr.append(info['sinr'])
                
                throughput = env_config.bandwidth_hz * np.log2(1 + 10 ** (info['sinr'] / 10))
                ep_throughput.append(throughput)
                ep_latency.append(info['latency'])
                
                state = next_state
                
                if done:
                    break
            
            cav['agent'].update_epsilon()
            
            episode_metrics['sinr'].append(np.mean(ep_sinr))
            episode_metrics['throughput'].append(np.mean(ep_throughput))
            episode_metrics['latency'].append(np.mean(ep_latency))
            episode_metrics['cumulative_reward'].append(total_reward)
            episode_metrics['loss'].append(loss if loss > 0 else 0)
        
        # Federated aggregation
        if (episode + 1) % fed_config.aggregation_frequency == 0:
            # Collect weights from all CAVs
            all_weights = [cav['agent'].q_network.get_weights() for cav in cavs]
            
            # Federated averaging
            avg_weights = {}
            for key in all_weights[0].keys():
                weights_stack = np.array([w[key] for w in all_weights])
                avg_weights[key] = np.mean(weights_stack, axis=0)
            
            # Apply momentum if enabled
            if fed_config.use_momentum:
                if momentum_buffer is None:
                    momentum_buffer = {k: np.zeros_like(v) for k, v in avg_weights.items()}
                
                for key in avg_weights.keys():
                    # Get previous global weights (from first CAV as reference)
                    prev_weights = cavs[0]['agent'].q_network.get_weights()
                    
                    # Compute update
                    update = avg_weights[key] - prev_weights[key]
                    
                    # Apply momentum
                    momentum_buffer[key] = (fed_config.momentum_beta * momentum_buffer[key] + 
                                           (1 - fed_config.momentum_beta) * update)
                    
                    # Update averaged weights
                    avg_weights[key] = prev_weights[key] + momentum_buffer[key]
            
            # Distribute updated weights to all CAVs
            for cav in cavs:
                if fed_config.personalization_weight > 0:
                    # Personalized federated learning
                    local_weights = cav['agent'].q_network.get_weights()
                    personalized_weights = {}
                    for key in avg_weights.keys():
                        personalized_weights[key] = (
                            (1 - fed_config.personalization_weight) * avg_weights[key] +
                            fed_config.personalization_weight * local_weights[key]
                        )
                    cav['agent'].q_network.set_weights(personalized_weights)
                else:
                    cav['agent'].q_network.set_weights(avg_weights)
        
        # Update target networks
        if (episode + 1) % params.update_target_every == 0:
            for cav in cavs:
                cav['agent'].update_target_network()
        
        # Aggregate metrics
        for key in global_metrics.keys():
            global_metrics[key].append(np.mean(episode_metrics[key]))
        
        if (episode + 1) % 200 == 0:
            print(f"Episode {episode+1}/{params.num_episodes}, "
                  f"Avg SINR: {global_metrics['sinr'][-1]:.2f} dB, "
                  f"Epsilon: {cavs[0]['agent'].epsilon:.3f}")
    
    return global_metrics



## Plotting Figures

def plot_training_curves(centralized_metrics: Dict, federated_metrics: Dict,
                         save_path: str = './', suffix: str = ''):
    """Plot training curves in separate figures"""
    
    episodes = np.arange(1, len(centralized_metrics['sinr']) + 1)
    
    # Figure 1: SINR over time
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, centralized_metrics['sinr'], 'b-', 
            label='Centralized DQL', linewidth=1.5, alpha=0.7)
    ax.plot(episodes, federated_metrics['sinr'], 'r-', 
            label='Federated DQL', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('SINR (dB)', fontsize=12)
    ax.set_title('SINR Over Training Episodes', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}sinr_training{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"SINR plot saved to {save_path}sinr_training{suffix}.png")
    
    # Figure 2: Throughput over time
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, np.array(centralized_metrics['throughput']) / 1e6, 'b-', 
            label='Centralized DQL', linewidth=1.5, alpha=0.7)
    ax.plot(episodes, np.array(federated_metrics['throughput']) / 1e6, 'r-', 
            label='Federated DQL', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('Throughput (Mbps)', fontsize=12)
    ax.set_title('Throughput Over Training Episodes', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}throughput_training{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Throughput plot saved to {save_path}throughput_training{suffix}.png")
    
    # Figure 3: Latency over time
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, centralized_metrics['latency'], 'b-', 
            label='Centralized DQL', linewidth=1.5, alpha=0.7)
    ax.plot(episodes, federated_metrics['latency'], 'r-', 
            label='Federated DQL', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('Latency (ms)', fontsize=12)
    ax.set_title('Latency Over Training Episodes', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}latency_training{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Latency plot saved to {save_path}latency_training{suffix}.png")
    
    # Figure 4: Cumulative reward over time
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, centralized_metrics['cumulative_reward'], 'b-', 
            label='Centralized DQL', linewidth=1.5, alpha=0.7)
    ax.plot(episodes, federated_metrics['cumulative_reward'], 'r-', 
            label='Federated DQL', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('Cumulative Reward', fontsize=12)
    ax.set_title('Cumulative Reward Over Training Episodes', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}reward_training{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Reward plot saved to {save_path}reward_training{suffix}.png")


def plot_performance_comparison(centralized_metrics: Dict, federated_metrics: Dict,
                                save_path: str = './', suffix: str = ''):
    """Plot final performance comparison bar chart"""
    
    last_n = 100
    metrics_names = ['SINR (dB)', 'Throughput (Mbps)', 'Latency (ms)']
    cent_vals = [
        np.mean(centralized_metrics['sinr'][-last_n:]),
        np.mean(centralized_metrics['throughput'][-last_n:]) / 1e6,
        np.mean(centralized_metrics['latency'][-last_n:])
    ]
    fed_vals = [
        np.mean(federated_metrics['sinr'][-last_n:]),
        np.mean(federated_metrics['throughput'][-last_n:]) / 1e6,
        np.mean(federated_metrics['latency'][-last_n:])
    ]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, cent_vals, width, label='Centralized', color='blue', alpha=0.7)
    bars2 = ax.bar(x + width/2, fed_vals, width, label='Federated', color='red', alpha=0.7)
    
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Final Performance Comparison (Last 100 Episodes)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, rotation=15, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}performance_comparison{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Performance comparison saved to {save_path}performance_comparison{suffix}.png")


def plot_convergence_analysis(centralized_metrics: Dict, federated_metrics: Dict,
                               save_path: str = './', suffix: str = ''):
    """Plot convergence speed analysis"""
    
    episodes = np.arange(1, len(centralized_metrics['sinr']) + 1)
    
    # Figure: SINR convergence with threshold
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, centralized_metrics['sinr'], 'b-', label='Centralized DQL', linewidth=1.5)
    ax.plot(episodes, federated_metrics['sinr'], 'r-', label='Federated DQL', linewidth=1.5)
    
    # Mark convergence points
    threshold = 10  # dB
    for metrics, color, name in [(centralized_metrics, 'blue', 'Cent'), 
                                  (federated_metrics, 'red', 'Fed')]:
        sinr = metrics['sinr']
        converged_idx = np.where(np.array(sinr) >= threshold)[0]
        if len(converged_idx) > 0:
            first_converge = converged_idx[0]
            ax.axvline(x=first_converge, color=color, linestyle=':', alpha=0.7)
            ax.annotate(f'{name}: ep {first_converge}', xy=(first_converge, threshold),
                       xytext=(first_converge + 50, threshold + 1), fontsize=10)
    
    ax.axhline(y=threshold, color='green', linestyle='--', alpha=0.5, label=f'Target: {threshold} dB')
    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('SINR (dB)', fontsize=12)
    ax.set_title('Convergence Speed Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}convergence_analysis{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Convergence analysis saved to {save_path}convergence_analysis{suffix}.png")


def plot_cumulative_performance(centralized_metrics: Dict, federated_metrics: Dict,
                                save_path: str = './', suffix: str = ''):
    """Plot cumulative SINR over time"""
    
    episodes = np.arange(1, len(centralized_metrics['sinr']) + 1)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    cent_cumsum = np.cumsum(centralized_metrics['sinr'])
    fed_cumsum = np.cumsum(federated_metrics['sinr'])
    ax.plot(episodes, cent_cumsum, 'b-', label='Centralized DQL', linewidth=1.5)
    ax.plot(episodes, fed_cumsum, 'r-', label='Federated DQL', linewidth=1.5)
    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('Cumulative SINR (dB)', fontsize=12)
    ax.set_title('Cumulative SINR Over Time', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}cumulative_sinr{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Cumulative SINR saved to {save_path}cumulative_sinr{suffix}.png")


## Multi-Run over 5 indepedent runs

def run_multiple_experiments(params: HyperParameters, env_config: EnvironmentConfig,
                             fed_config: FederatedConfig, num_runs: int = 5,
                             save_path: str = './'):
    """Run experiments multiple times and compute statistics"""
    
    print("\n" + "=" * 80)
    print(f"RUNNING {num_runs} INDEPENDENT EXPERIMENTS")
    print("=" * 80)
    
    # Storage for all runs
    all_centralized_metrics = []
    all_federated_metrics = []
    
    for run in range(num_runs):
        print(f"\n{'='*80}")
        print(f"RUN {run + 1}/{num_runs}")
        print(f"{'='*80}")
        
        # Set different random seed for each run
        np.random.seed(42 + run)
        
        # Train both approaches
        centralized_metrics = train_centralized_dql(params, env_config)
        federated_metrics = train_federated_dql_improved(params, env_config, fed_config)
        
        all_centralized_metrics.append(centralized_metrics)
        all_federated_metrics.append(federated_metrics)
    
    # Compute statistics across runs
    print("\n" + "=" * 80)
    print("COMPUTING STATISTICS ACROSS RUNS")
    print("=" * 80)
    
    stats_centralized = compute_statistics(all_centralized_metrics)
    stats_federated = compute_statistics(all_federated_metrics)
    
    # Generate plots with error bars
    print("\nGenerating plots with mean ± std...")
    plot_with_statistics(stats_centralized, stats_federated, num_runs, save_path)
    
    # Print final summary
    print_statistics_summary(stats_centralized, stats_federated, num_runs)
    
    return stats_centralized, stats_federated, all_centralized_metrics, all_federated_metrics


def compute_statistics(all_metrics: List[Dict]) -> Dict:
    """Compute mean and std across multiple runs"""
    
    stats = {}
    metric_keys = all_metrics[0].keys()
    
    for key in metric_keys:
        # Stack all runs for this metric
        stacked = np.array([metrics[key] for metrics in all_metrics])
        
        # Compute mean and std across runs
        stats[key] = {
            'mean': np.mean(stacked, axis=0),
            'std': np.std(stacked, axis=0),
            'min': np.min(stacked, axis=0),
            'max': np.max(stacked, axis=0)
        }
    
    return stats


def plot_with_statistics(stats_centralized: Dict, stats_federated: Dict,
                         num_runs: int, save_path: str = './'):
    """Plot training curves with mean ± std"""
    
    num_episodes = len(stats_centralized['sinr']['mean'])
    episodes = np.arange(1, num_episodes + 1)
    
    # Figure 1: SINR with error bands
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Centralized
    mean_c = stats_centralized['sinr']['mean']
    std_c = stats_centralized['sinr']['std']
    ax.plot(episodes, mean_c, 'b-', label='Centralized DQL', linewidth=2)
    ax.fill_between(episodes, mean_c - std_c, mean_c + std_c, 
                     color='blue', alpha=0.2, label='± 1 std (Centralized)')
    
    # Federated
    mean_f = stats_federated['sinr']['mean']
    std_f = stats_federated['sinr']['std']
    ax.plot(episodes, mean_f, 'r-', label='Federated DQL', linewidth=2)
    ax.fill_between(episodes, mean_f - std_f, mean_f + std_f, 
                     color='red', alpha=0.2, label='± 1 std (Federated)')
    
    ax.set_xlabel('Episodes', fontsize=13)
    ax.set_ylabel('SINR (dB)', fontsize=13)
    ax.set_title(f'SINR Over Training (Mean ± Std, {num_runs} runs)', 
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}sinr_with_std.png', dpi=150, bbox_inches='tight')
    # plt.savefig('sinr_with_std.png')
    plt.close()
    print(f"SINR with std saved to {save_path}sinr_with_std.png")
    # print('sinr_with_std.png')
    
    # Figure 2: Throughput with error bands
    fig, ax = plt.subplots(figsize=(12, 7))
    
    mean_c = stats_centralized['throughput']['mean'] / 1e6
    std_c = stats_centralized['throughput']['std'] / 1e6
    ax.plot(episodes, mean_c, 'b-', label='Centralized DQL', linewidth=2)
    ax.fill_between(episodes, mean_c - std_c, mean_c + std_c, 
                     color='blue', alpha=0.2, label='± 1 std (Centralized)')
    
    mean_f = stats_federated['throughput']['mean'] / 1e6
    std_f = stats_federated['throughput']['std'] / 1e6
    ax.plot(episodes, mean_f, 'r-', label='Federated DQL', linewidth=2)
    ax.fill_between(episodes, mean_f - std_f, mean_f + std_f, 
                     color='red', alpha=0.2, label='± 1 std (Federated)')
    
    ax.set_xlabel('Episodes', fontsize=13)
    ax.set_ylabel('Throughput (Mbps)', fontsize=13)
    ax.set_title(f'Throughput Over Training (Mean ± Std, {num_runs} runs)', 
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}throughput_with_std.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Throughput with std saved to {save_path}throughput_with_std.png")
    
    # Figure 3: Latency with error bands
    fig, ax = plt.subplots(figsize=(12, 7))
    
    mean_c = stats_centralized['latency']['mean']
    std_c = stats_centralized['latency']['std']
    ax.plot(episodes, mean_c, 'b-', label='Centralized DQL', linewidth=2)
    ax.fill_between(episodes, mean_c - std_c, mean_c + std_c, 
                     color='blue', alpha=0.2, label='± 1 std (Centralized)')
    
    mean_f = stats_federated['latency']['mean']
    std_f = stats_federated['latency']['std']
    ax.plot(episodes, mean_f, 'r-', label='Federated DQL', linewidth=2)
    ax.fill_between(episodes, mean_f - std_f, mean_f + std_f, 
                     color='red', alpha=0.2, label='± 1 std (Federated)')
    
    ax.set_xlabel('Episodes', fontsize=13)
    ax.set_ylabel('Latency (ms)', fontsize=13)
    ax.set_title(f'Latency Over Training (Mean ± Std, {num_runs} runs)', 
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}latency_with_std.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Latency with std saved to {save_path}latency_with_std.png")
    
    # Figure 4: Cumulative reward with error bands
    fig, ax = plt.subplots(figsize=(12, 7))
    
    mean_c = stats_centralized['cumulative_reward']['mean']
    std_c = stats_centralized['cumulative_reward']['std']
    ax.plot(episodes, mean_c, 'b-', label='Centralized DQL', linewidth=2)
    ax.fill_between(episodes, mean_c - std_c, mean_c + std_c, 
                     color='blue', alpha=0.2, label='± 1 std (Centralized)')
    
    mean_f = stats_federated['cumulative_reward']['mean']
    std_f = stats_federated['cumulative_reward']['std']
    ax.plot(episodes, mean_f, 'r-', label='Federated DQL', linewidth=2)
    ax.fill_between(episodes, mean_f - std_f, mean_f + std_f, 
                     color='red', alpha=0.2, label='± 1 std (Federated)')
    
    ax.set_xlabel('Episodes', fontsize=13)
    ax.set_ylabel('Cumulative Reward', fontsize=13)
    ax.set_title(f'Cumulative Reward Over Training (Mean ± Std, {num_runs} runs)', 
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_path}reward_with_std.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Reward with std saved to {save_path}reward_with_std.png")
    
    # Figure 5: Final performance comparison with error bars
    fig, ax = plt.subplots(figsize=(10, 6))
    
    last_n = 100
    metrics_names = ['SINR (dB)', 'Throughput (Mbps)', 'Latency (ms)']
    
    cent_means = [
        np.mean(stats_centralized['sinr']['mean'][-last_n:]),
        np.mean(stats_centralized['throughput']['mean'][-last_n:]) / 1e6,
        np.mean(stats_centralized['latency']['mean'][-last_n:])
    ]
    cent_stds = [
        np.mean(stats_centralized['sinr']['std'][-last_n:]),
        np.mean(stats_centralized['throughput']['std'][-last_n:]) / 1e6,
        np.mean(stats_centralized['latency']['std'][-last_n:])
    ]
    
    fed_means = [
        np.mean(stats_federated['sinr']['mean'][-last_n:]),
        np.mean(stats_federated['throughput']['mean'][-last_n:]) / 1e6,
        np.mean(stats_federated['latency']['mean'][-last_n:])
    ]
    fed_stds = [
        np.mean(stats_federated['sinr']['std'][-last_n:]),
        np.mean(stats_federated['throughput']['std'][-last_n:]) / 1e6,
        np.mean(stats_federated['latency']['std'][-last_n:])
    ]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, cent_means, width, yerr=cent_stds, 
                   label='Centralized', color='blue', alpha=0.7, capsize=5)
    bars2 = ax.bar(x + width/2, fed_means, width, yerr=fed_stds,
                   label='Federated', color='red', alpha=0.7, capsize=5)
    
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title(f'Final Performance (Mean ± Std, {num_runs} runs)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, rotation=15, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}final_performance_with_std.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Final performance with std saved to {save_path}final_performance_with_std.png")


def print_statistics_summary(stats_centralized: Dict, stats_federated: Dict, num_runs: int):
    """Print detailed summary with statistics"""
    
    print("\n" + "=" * 90)
    print(f"PERFORMANCE SUMMARY ACROSS {num_runs} RUNS (Mean ± Std)")
    print("=" * 90)
    
    last_n = 100
    
    print(f"\n{'Metric':<25} {'Centralized DQL':>25} {'Federated DQL':>25} {'Improvement':>12}")
    print("-" * 90)
    
    comparisons = [
        ('Avg SINR (dB)', 'sinr', False),
        ('Avg Throughput (Mbps)', 'throughput', False, 1e6),
        ('Avg Latency (ms)', 'latency', True),
        ('Avg Cumulative Reward', 'cumulative_reward', False),
    ]
    
    for item in comparisons:
        name, key, lower_better = item[0], item[1], item[2]
        scale = item[3] if len(item) > 3 else 1
        
        cent_mean = np.mean(stats_centralized[key]['mean'][-last_n:]) / scale
        cent_std = np.mean(stats_centralized[key]['std'][-last_n:]) / scale
        
        fed_mean = np.mean(stats_federated[key]['mean'][-last_n:]) / scale
        fed_std = np.mean(stats_federated[key]['std'][-last_n:]) / scale
        
        if lower_better:
            improvement = ((cent_mean - fed_mean) / cent_mean) * 100 if cent_mean != 0 else 0
        else:
            improvement = ((fed_mean - cent_mean) / abs(cent_mean)) * 100 if cent_mean != 0 else 0
        
        cent_str = f"{cent_mean:.2f} ± {cent_std:.2f}"
        fed_str = f"{fed_mean:.2f} ± {fed_std:.2f}"
        
        print(f"{name:<25} {cent_str:>25} {fed_str:>25} {improvement:>+11.1f}%")
    
    print("\n" + "=" * 90)
    print("Positive improvement % indicates Federated DQL performed better")
    print("=" * 90)


## Entry point

def main():
    """Main function for multiple runs"""
    
    # Configuration
    params = HyperParameters(
        num_episodes=2000,
        max_steps=100,
        update_target_every=20,
        learning_rate=0.001,
        discount_factor=0.95,
        epsilon_start=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.1,
        delta=0.5,
        buffer_size=10000,
        batch_size=64,
        window_size=10
    )
    
    env_config = EnvironmentConfig(
        p_noise_dbm=-100,
        num_interferers=30,
        bandwidth_hz=10e6,
        velocity=10,
        time_step=0.1,
        area_size=100,
        vehicle_height=1.5
    )
    
    fed_config = FederatedConfig(
        num_cavs=5,
        local_epochs=1,
        aggregation_frequency=1,
        participation_rate=1.0,
        use_momentum=True,
        momentum_beta=0.9
    )
    
    save_path = 'C:/Users/soguchie/OneDrive - purdue.edu/Courses/Fall 2025/ECE 69500MLCC/'
    
    # Number of independent runs
    num_runs = 5
    
    print("\n" + "=" * 80)
    print("FEDERATED DQL FOR CAV INTERFERENCE MITIGATION")
    print("Multiple Runs with Statistical Analysis")
    print("=" * 80)
    
    # Run multiple experiments
    stats_centralized, stats_federated, all_cent, all_fed = run_multiple_experiments(
        params, env_config, fed_config, num_runs, save_path
    )
    
    print(f"\nAll outputs saved to {save_path}")
    
    return stats_centralized, stats_federated, all_cent, all_fed


if __name__ == "__main__":
    stats_centralized, stats_federated, all_cent, all_fed = main()