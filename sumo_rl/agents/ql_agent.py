"""Q-learning Agent class."""

from sumo_rl.exploration.epsilon_greedy import EpsilonGreedy,EpsilonGreedyMultiBinary
from gymnasium import spaces
from sumo_rl.util import state2index,index2state
import numpy as np
class QLAgent:
    """Q-learning Agent class."""

    def __init__(self, starting_state, state_space, action_space, alpha=0.5, gamma=0.95, exploration_strategy=EpsilonGreedy()):
        """Initialize Q-learning agent."""
        self.state = starting_state
        self.state_space = state_space
        self.action_space = action_space
        self.action = None
        self.alpha = alpha
        self.gamma = gamma
        self.q_table = {self.state: self.default_q_value()}
        self.exploration = exploration_strategy
        self.acc_reward = 0
    
    def default_q_value(self):
        return [0 for _ in range(self.action_space.n)]

    def act(self,is_infer=False):
        """Choose action based on Q-table."""
        # return self.action_space.sample()  #DEBUG random action
        if is_infer:
            if self.state not in self.q_table:
                print(f"state not in q_table: {self.state}")
                self.q_table[self.state] = self.default_q_value()
            self.action = np.argmax(self.q_table[self.state])
        else:
            self.action = self.exploration.choose(self.q_table, self.state, self.action_space)
        return self.action

    def learn(self, next_state, reward, done=False):
        """Update Q-table with new experience."""
        # return #DEBUG random action
        if next_state not in self.q_table:
            self.q_table[next_state] = self.default_q_value()

        s = self.state
        s1 = next_state
        a = self.action
        self.q_table[s][a] = self.q_table[s][a] + self.alpha * (
            reward + self.gamma * max(self.q_table[s1]) - self.q_table[s][a]
        )
        self.state = s1
        self.acc_reward += reward

class QLAgentMultiBinary:
    """Q-learning Agent class."""

    def __init__(self, starting_state, state_space, action_space, alpha=0.5, gamma=0.95, exploration_strategy=EpsilonGreedyMultiBinary()):
        """Initialize Q-learning agent."""
        self.state = starting_state
        self.state_space = state_space
        assert self.state_space.shape[0]==len(starting_state)
        self.action_space = action_space
        assert isinstance(action_space, spaces.MultiBinary)
        self.action = None
        self.alpha = alpha
        self.gamma = gamma
        self.q_table = {self.state: self.default_q_value()}
        self.exploration = exploration_strategy
        self.acc_reward = 0

    def default_q_value(self):
        return [0 for _ in range(2**self.action_space.n)]

    def act(self,is_infer=False):
        """Choose action based on Q-table."""
        if is_infer:
            if self.state not in self.q_table:
                self.q_table[self.state] = self.default_q_value()
                print(f"state not in q_table: {self.state}")
            action = np.argmax(self.q_table[self.state])
            self.action = index2state(action, self.action_space.n)
        else:
            self.action = self.exploration.choose(self.q_table, self.state, self.action_space)
        return self.action

    def learn(self, next_state, reward, done=False):
        """Update Q-table with new experience."""
        assert self.state_space.shape[0]==len(next_state)
        if next_state not in self.q_table:
            self.q_table[next_state] = self.default_q_value()

        s = self.state
        s1 = next_state
        a = state2index(self.action)
        self.q_table[s][a] = self.q_table[s][a] + self.alpha * (
            reward + self.gamma * max(self.q_table[s1]) - self.q_table[s][a]
        )
        self.state = s1
        self.acc_reward += reward