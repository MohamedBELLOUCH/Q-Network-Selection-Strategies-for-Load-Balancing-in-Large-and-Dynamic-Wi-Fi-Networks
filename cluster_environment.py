import numpy as np

class Cluster_Environment:
    """
    A class representing a WiFi 802.11ax network environment for RL-based load balancing.
    Manages APs and STAs, with state, action, and reward for downlink phase.
    """
    def __init__(self, stas, aps, seed=None):
        """
        Initialize the environment with APs and STAs.

        Args:
            num_aps (int): Number of Access Points.
            num_stas (int): Number of Stations.
            ap_params (list): List of dicts with AP parameters (position, central_freq, etc.).
            sta_params (list): List of dicts with STA parameters (position, data_rates, etc.).
            seed (int, optional): Random seed for reproducibility.
        """
        if seed is not None:
            np.random.seed(seed)

        self.stas = stas
        self.aps = aps
        self.num_stas = len(stas)
        self.num_aps = len(aps)
        self.connection_matrix = np.zeros((self.num_stas, self.num_aps), dtype=int)  # Binary STA-AP connections

        # State dimensions: SINRs (num_stas * num_aps), STA data rates (num_stas), AP loads (num_aps)
        self.state_dim = (self.num_stas * self.num_aps) + self.num_stas + self.num_aps
        self.action_dim = (self.num_stas, self.num_aps)  # Binary matrix shape

    def reset(self):
        """
        Reset the environment to initial state.

        Returns:
            np.ndarray: Initial state vector.
        """
        # the max Rssi association in the moment of initialization
        # Disconnect all STAs
        for sta in self.stas:
            sta.assign_to_ap(None)
        self.connection_matrix = np.zeros((self.num_stas, self.num_aps), dtype=int)

        # Update AP loads
        for ap in self.aps:
            ap.update_load()

        return self._get_state()

    def get_max_rssi_association_matrix(self):
        """
        Compute the association matrix based on the maximum RSSI approach.

        Returns:
            np.ndarray: Binary matrix of shape (num_stas, num_aps) where entry [i,j] = 1
                        if STA i is connected to AP j with the highest RSSI, else 0.
        """
        # Get state to compute RSSI
        state = self._get_state()

        # Compute RSSI (as in _get_state)
        ap_pos = np.array([ap.position for ap in self.aps])  # (num_aps, 3)
        sta_pos = np.array([sta.position for sta in self.stas])  # (num_stas, 3)
        distances = np.linalg.norm(sta_pos[:, np.newaxis] - ap_pos, axis=2)  # (num_stas, num_aps)
        fspl = 20 * np.log10(distances + 1e-6) + 20 * np.log10(self.aps[0].central_freq * 1e9 / 3e8)
        rssi = self.aps[0].tx_power - fspl  # (num_stas, num_aps)

        # Initialize association matrix
        association_matrix = np.zeros((self.num_stas, self.num_aps), dtype=int)

        # Assign each STA to the AP with max RSSI
        for i in range(self.num_stas):
            max_rssi_ap = np.argmax(rssi[i])  # Index of AP with highest RSSI for STA i
            association_matrix[i, max_rssi_ap] = 1

        return association_matrix

    def step(self, action_ind, decision_time, beta=.1):
        """
        Execute an action and return the next state, reward, and done flag.

        Args:
            action (np.ndarray): Binary matrix (num_stas x num_aps) of STA-AP connections.

        Returns:
            tuple: (next_state, reward, done, info)
                - next_state (np.ndarray): Next state vector.
                - reward (float): Reward (constant placeholder).
                - done (bool): Whether the episode is done (always False for now).
                - info (dict): Additional information.
        """
        # Validate action
        # action = np.array(action, dtype=int)
        # or extract the matrix representation from an index

        assert action_ind <= self.num_aps**self.num_stas

        digits = []
        while action_ind > 0:
            digits.append(action_ind % self.num_aps)
            action_ind //= self.num_aps
        l = digits + [0]*(self.num_stas-len(digits))
        action_rep = np.zeros((self.num_stas, self.num_aps))
        for i in range(len(l)):
            action_rep[i][l[i]] = 1

        action = action_rep

        if action.shape != (self.num_stas, self.num_aps) or not np.all((action == 0) | (action == 1)):
            raise ValueError("Action must be a binary matrix of shape (num_stas, num_aps).")

        # Ensure each STA is connected to at most one AP
        if np.any(np.sum(action, axis=1) > 1):
            raise ValueError("Each STA can connect to at most one AP.")

        # Apply action: Update connections
        self.connection_matrix = action
        for i, sta in enumerate(self.stas):
            # Find the AP (if any) the STA is assigned to
            ap_idx = np.where(action[i] == 1)[0]
            ap = self.aps[ap_idx[0]] if len(ap_idx) > 0 else None
            sta.assign_to_ap(ap, decision_time)

        # Update AP loads
        for ap in self.aps:
            ap.update_load()

        # Compute next state and reward
        # next_state = self._get_state()
        # in this version, the next state is the state observed in the next decision time
        reward = self._get_reward(decision_time, beta)
        # done = False  # Placeholder: Episodes don't terminate unless specified
        # info = {}

        return reward

    def set_action(self, action_ind):
        """
        Execute an action.

        Args:
            action (int): action index.
        """
        # Validate action
        # action = np.array(action, dtype=int)
        # or extract the matrix representation from an index

        assert action_ind <= self.num_aps**self.num_stas

        digits = []
        while action_ind > 0:
            digits.append(action_ind % self.num_aps)
            action_ind //= self.num_aps
        l = digits + [0]*(self.num_stas-len(digits))
        action_rep = np.zeros((self.num_stas, self.num_aps))
        for i in range(len(l)):
            action_rep[i][l[i]] = 1

        action = action_rep

        if action.shape != (self.num_stas, self.num_aps) or not np.all((action == 0) | (action == 1)):
            raise ValueError("Action must be a binary matrix of shape (num_stas, num_aps).")

        # Ensure each STA is connected to at most one AP
        if np.any(np.sum(action, axis=1) > 1):
            raise ValueError("Each STA can connect to at most one AP.")

        # Apply action: Update connections
        self.connection_matrix = action
        for i, sta in enumerate(self.stas):
            # Find the AP (if any) the STA is assigned to
            ap_idx = np.where(action[i] == 1)[0]
            ap = self.aps[ap_idx[0]] if len(ap_idx) > 0 else None
            sta.assign_to_ap(ap)

        # Update AP loads
        for ap in self.aps:
            ap.update_load()

    def _get_state(self, t):
        """
        Compute the state vector using vectorized operations: [SINRs, STA data rates, AP loads].

        Returns:
            np.ndarray: State vector.
        """
        ap_pos = np.array([ap.position for ap in self.aps])  # (num_aps, 3)
        sta_pos = np.array([sta.get_position(t) for sta in self.stas])  # (num_stas, 3)

        # Vectorized distance calculation
        distances = np.linalg.norm(sta_pos[:, np.newaxis] - ap_pos, axis=2)  # (num_stas, num_aps)

        # Vectorized path loss (log-distance model, no shadowing)
        fspl = 20 * np.log10(distances + 1e-6) + 20 * np.log10(self.aps[0].central_freq * 1e9 / 3e8)
        rssi = self.aps[0].tx_power - fspl  # (num_stas, num_aps)
        rssi = rssi.T # to facilitate visual interpretation

        # Vectorized SNR
        noise_power = self.aps[0].psd_noise + 10 * np.log10(self.aps[0].bandwidth * 1e6)
        sinrs = rssi - noise_power  # (num_stas, num_aps)

        # STA data rates and AP loads
        data_rates = np.array([sta.get_data_rate(t) for sta in self.stas])  # (num_stas,)
        loads = np.array([ap.load for ap in self.aps])  # (num_aps,)

        return np.concatenate([sinrs.flatten(), data_rates, loads])

    def _get_reward(self, decision_time, beta=.1):
        """
        Compute the reward (placeholder: constant value).

        Returns:
            float: Reward value.
        """
        beta = .1
        S = self._get_state(decision_time)
        sinrs = S[:self.num_stas*self.num_aps].reshape(self.num_aps, self.num_stas).T
        data_rates = S[self.num_stas*self.num_aps: self.num_stas*self.num_aps + self.num_stas]
        loads = S[-self.num_aps:]
        c = self.connection_matrix
        m = np.mean(data_rates)
        coeff = max(data_rates)-min(data_rates)
        smooth_rates = data_rates
        if coeff != 0:
            smooth_rates = np.array([m+(x-m)*np.exp(-beta*coeff*np.abs(x-m)) for x in data_rates])
        r = 0
        for n in range(self.num_stas):
            for m in range(self.num_aps):
                if c[n, m]:
                    r += (self.aps[0].bandwidth*np.log(1 + sinrs[n, m]))/(smooth_rates[n]*(np.log(loads[m]+1)))
                    #r += (self.aps[0].bandwidth*np.log(1 + sinrs[n, m]))/(data_rates[n]*(np.log(loads[m]+1)))
        return r