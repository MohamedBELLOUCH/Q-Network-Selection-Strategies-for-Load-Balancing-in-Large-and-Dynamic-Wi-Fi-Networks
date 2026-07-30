import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import copy
from collections import deque
from pymle.models import OrnsteinUhlenbeck
from pymle.sim.Simulator1D import Simulator1D

from utils import matrix_representation
from cluster_environment import Cluster_Environment

class ReplayBuffer:
    """
    Experience replay buffer to store transitions.
    """
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(
            *random.sample(self.buffer, batch_size)
        )

        # Stack through NumPy first. Constructing a tensor directly from a
        # list/tuple of NumPy arrays is substantially slower in PyTorch.
        state = torch.from_numpy(np.stack(state).astype(np.float32, copy=False))
        action = torch.from_numpy(np.asarray(action, dtype=np.int64))
        reward = torch.from_numpy(np.asarray(reward, dtype=np.float32))
        next_state = torch.from_numpy(
            np.stack(next_state).astype(np.float32, copy=False)
        )
        done = torch.from_numpy(np.asarray(done, dtype=np.float32))

        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)
    

class DQN(nn.Module):
    """
    Neural network for Q-value approximation of state-action pairs.
    """
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, state_dim + action_dim),
            nn.Linear(state_dim + action_dim, 1)  # Single Q-value for state-action pair
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)  # Concatenate state and action
        return self.network(x)
    
    def get_parameters(self):
        """
        Returns a deep copy of the agent's parameters.
        """
        return copy.deepcopy(self.state_dict())
    
    def update_parameters(self, parameters, strict=True):
        """
        Updates the agent's parameters.

        Parameters
        ----------
        parameters : dict or nn.Module
            The new parameters. This can either be:
            - a state_dict
            - another PyTorch model.

        strict : bool
            Whether the keys in parameters must exactly match the agent's keys.
        """
        if isinstance(parameters, nn.Module):
            parameters = parameters.state_dict()

        self.load_state_dict(copy.deepcopy(parameters), strict=strict)

        return self
    

class DQNAgent:
    """
    DQN agent for WiFi load balancing, with Q-network taking state and action matrix.
    """
    def __init__(self, 
                 env, 
                 initial_parameters,
                 epsilon_start,
                 learning_rate=1e-3, 
                 gamma=0.99, 
                 buffer_capacity=100,
                 batch_size=50,  
                 epsilon_end=0.1, 
                 epsilon_decay=0.999,
                 target_update_freq=100):
        self.env = env
        self.state_dim = env.num_stas*env.num_aps + env.num_stas + env.num_aps
        self.action_space_size = env.num_aps ** env.num_stas
        self.action_dim = env.num_aps * env.num_stas  # Flattened action matrix size
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.step_count = 0
        
        # Initialize networks
        self.policy_net = DQN(self.state_dim, self.action_dim)
        self.target_net = DQN(self.state_dim, self.action_dim)
        self.policy_net.update_parameters(initial_parameters)
        self.target_net.update_parameters(initial_parameters)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(buffer_capacity)

    def get_parameters(self):
        return self.policy_net.get_parameters()

    def action_representation(self, action_ind):
        """
        Convert action index to binary matrix using environment's function.
        """
        # Assuming env.matrix_representation returns a numpy array of shape (num_stas, num_aps)
        matrix = matrix_representation(action_ind, self.env.num_stas, self.env.num_aps)
        return matrix.flatten().astype(np.float32)

    def select_action(self, state, exploration = True):
        """
        Select action index using epsilon-greedy policy.
        """
        if random.random() < self.epsilon and exploration:
            return random.randint(0, self.action_space_size - 1)

        state = np.asarray(state, dtype=np.float32)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            raise ValueError("Invalid state")
        state_tensor = torch.from_numpy(state).unsqueeze(0)

        max_q = float('-inf')
        best_action = 0
        with torch.no_grad():
            for action_ind in range(self.action_space_size):
                action_matrix = self.action_representation(action_ind)
                action_tensor = torch.from_numpy(action_matrix).unsqueeze(0)
                q_value = self.policy_net(state_tensor, action_tensor)
                if q_value.item() > max_q:
                    max_q = q_value.item()
                    best_action = action_ind
        return best_action

    def train_step(self):
        """
        Perform one training step.
        """
        if len(self.replay_buffer) < self.batch_size:
            return

        state, action, reward, next_state, done = self.replay_buffer.sample(
            self.batch_size
        )

        # Compute Q-values for current state-action pairs. Stack through NumPy
        # before creating the tensor to avoid the slow list-of-arrays path.
        action_matrices = np.stack([
            self.action_representation(action_ind)
            for action_ind in action.tolist()
        ])
        action_matrices = torch.from_numpy(action_matrices)
        q_values = self.policy_net(state, action_matrices).squeeze(1)

        # Compute target Q-values
        with torch.no_grad():
            max_q_next = torch.zeros(self.batch_size)
            for i in range(self.batch_size):
                max_q = float('-inf')
                for action_ind in range(self.action_space_size):
                    action_matrix = self.action_representation(action_ind)
                    action_tensor = torch.from_numpy(action_matrix).unsqueeze(0)
                    q_value = self.target_net(next_state[i:i+1], action_tensor)
                    max_q = max(max_q, q_value.item())
                max_q_next[i] = max_q
            target = reward + (1 - done) * self.gamma * max_q_next

        # Compute loss
        loss = nn.MSELoss()(q_values, target)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update target network
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train(self, num_episodes, max_steps=100):
        """
        Train the DQN agent.
        """
        episode_rewards = []
        for episode in range(num_episodes):
            state = self.env.reset()
            total_reward = 0
            for step in range(max_steps):
                action = self.select_action(state)
                next_state, reward, done, _ = self.env.step(action)
                self.replay_buffer.push(state, action, reward, next_state, done)
                self.train_step()
                state = next_state
                total_reward += reward
                if done:
                    break
            episode_rewards.append(total_reward)
            print(f"Episode {episode + 1}/{num_episodes}, Total Reward: {total_reward:.2f}, Epsilon: {self.epsilon:.3f}")
        return episode_rewards 
    

class DQL_MultiMDP_Agent:
    def __init__(
            self,
            identifier,
            first_decision_time, 
            upload_instant,
            controlled_stas,
            controlled_aps,
            n_interactions,
            omega = 1,
            episode_length = 100
            ):
        self.identifier = identifier
        self.controlled_stas = controlled_stas
        self.controlled_aps = controlled_aps
        self.first_decision_time = first_decision_time
        self.upload_instant = upload_instant
        self.MDP_class = (len(controlled_stas), len(controlled_aps))
        self.n_interactions = n_interactions
        self.episode_length = episode_length
        self.n_episodes = n_interactions // episode_length
        self.omega = omega
        
        self.current_episode_rewards = []
        self.cumulative_rewards_history = []
        self.rewards_history = []
        self.experience_sample = None

        self.local_environment = None
        self.DQN_agent = None
        self.associated_values = None
        
        self.Xi = None
        self.initial_diffusion_parameters = [.1, 1000, 10, 800] # to be calibrated later
        self.diffusion_parameters = None
        approximated_cumulative_rewards = None

    def initialize(self, global_update, STAs_dict, APs_dict):
        model_parameters = global_update[0][0]
        epsilon_start = global_update[0][1]
        stats = global_update[3]
        self.local_environment = Cluster_Environment([STAs_dict[sta_id] for sta_id in self.controlled_stas], 
                                                     [APs_dict[ap_id] for ap_id in self.controlled_aps])
        self.DQN_agent = DQNAgent(self.local_environment, model_parameters, epsilon_start)
        self.associated_values = [global_update[1], global_update[2]]

    def initialize_approx(self, global_update, STAs_dict, APs_dict, Xi):
        self.Xi = Xi
        self.cumulative_rewards_history = []
        self.rewards_history = []
        model_parameters = global_update[0][0]
        epsilon_start = global_update[0][1]
        stats = global_update[3]
        #As defined in the QDBMS class, the elements of stats are: mean, max, init, min
        if stats[0] == 0: #i.e. the agent is the first to come
            self.diffusion_parameters = self.initial_diffusion_parameters
        else:
            self.diffusion_parameters = np.array(stats[:3]+[1]) @ self.Xi

        self.local_environment = Cluster_Environment([STAs_dict[sta_id] for sta_id in self.controlled_stas], 
                                                     [APs_dict[ap_id] for ap_id in self.controlled_aps])
        self.DQN_agent = DQNAgent(self.local_environment, model_parameters, epsilon_start)
        self.associated_values = [global_update[1], global_update[2]]

        OU_model = OrnsteinUhlenbeck()
        OU_model.params = self.diffusion_parameters[:3]
        self.approximated_cumulative_rewards = Simulator1D(S0=self.diffusion_parameters[-1], 
                                                           M=self.n_episodes, 
                                                           dt=1, 
                                                           model=OU_model).sim_path().flatten()

    def interact(self, decision_time):
        state = self.local_environment._get_state(decision_time)
        action = self.DQN_agent.select_action(state)
        reward = self.local_environment.step(action, decision_time)
        self.current_episode_rewards.append(reward)
        self.rewards_history.append(reward)
        if not self.experience_sample:
            self.experience_sample = [state, action, reward, None]
            return None
        self.experience_sample[-1] = state
        self.DQN_agent.replay_buffer.push(self.experience_sample[0], 
                                          self.experience_sample[1], 
                                          self.experience_sample[2], 
                                          self.experience_sample[3], 
                                          False)
        self.experience_sample = [state, action, reward, None].copy()
        self.DQN_agent.train_step()
        if len(self.current_episode_rewards) == self.episode_length:
            self.cumulative_rewards_history.append(np.sum(self.current_episode_rewards))
            self.current_episode_rewards = []
    
    def interact_approx(self, decision_time):
        reward = self.approximated_cumulative_rewards[len(self.cumulative_rewards_history)] / self.episode_length
        self.current_episode_rewards.append(reward)
        self.rewards_history.append(reward)

        if len(self.current_episode_rewards) == self.episode_length:
            self.cumulative_rewards_history.append(np.sum(self.current_episode_rewards))
            self.current_episode_rewards = []
    
    def compute_associated_value_strategy_2(self, omega=0):
        E_old = self.associated_values[0] // self.episode_length
        R_old = self.associated_values[1]
        if not len(self.cumulative_rewards_history):
            return 0
        E_new = E_old + len(self.cumulative_rewards_history)
        S = np.sum([(1-omega**(E_old + h))*self.cumulative_rewards_history[h] for h in range(len(self.cumulative_rewards_history))])
        R_new = (1/E_new)*(E_old*R_old + S)
        return R_new
    
    def upload_condition_strategy_1(self, associated_value, threshold):
        I_old = self.associated_values[0]
        I = I_old + len(self.rewards_history)
        return I - associated_value - self.episode_length > threshold
    
    def upload_condition_strategy_2(self, associated_value, threshold, omega=0):
        n = self.local_environment.num_stas
        m = self.local_environment.num_aps
        return self.compute_associated_value_strategy_2(omega) - associated_value > n*m*threshold
    
    def get_local_update(self, omega=0):
        model_parameters = copy.deepcopy(self.DQN_agent.get_parameters()), self.DQN_agent.epsilon
        associated_value_1 = self.associated_values[0] + len(self.rewards_history)
        associated_value_2 = self.compute_associated_value_strategy_2(omega)
    
        stats = [np.mean(self.cumulative_rewards_history),
                 max(self.cumulative_rewards_history),
                 self.cumulative_rewards_history[-1],
                 min(self.cumulative_rewards_history)] if len(self.cumulative_rewards_history) else [0]*4
        
        return [model_parameters,
                associated_value_1,
                associated_value_2,
                stats]