import numpy as np

class QLearningPolicy:
    """Policy 4: Tabular Q-Learning Agent."""

    def __init__(self, action_dim: int, lr: float = 0.1, gamma: float = 0.95, epsilon: float = 0.1):
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}

    def _discretize_state(self, obs: np.ndarray) -> str:
        # Bin continuous features into state key tuple
        binned = np.round(obs, 1)
        return str(tuple(binned[:10]))

    def select_action(self, obs: np.ndarray) -> int:
        state_key = self._discretize_state(obs)
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_dim)

        if np.random.random() < self.epsilon:
            return int(np.random.randint(0, self.action_dim))
        else:
            return int(np.argmax(self.q_table[state_key]))

    def update(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool):
        s_key = self._discretize_state(obs)
        ns_key = self._discretize_state(next_obs)

        if s_key not in self.q_table:
            self.q_table[s_key] = np.zeros(self.action_dim)
        if ns_key not in self.q_table:
            self.q_table[ns_key] = np.zeros(self.action_dim)

        best_next_q = 0.0 if done else np.max(self.q_table[ns_key])
        current_q = self.q_table[s_key][action]
        td_target = reward + self.gamma * best_next_q
        self.q_table[s_key][action] += self.lr * (td_target - current_q)
