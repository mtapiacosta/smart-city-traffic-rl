import gym
from gym import spaces
import numpy as np

class TrafficEnv(gym.Env):
    """
    Custom Gym environment for a simple traffic signal control scenario.
    In this environment, the state is represented by the number of vehicles in each of the four lanes
    at an intersection. The RL agent decides whether to change the traffic signal (action = 1) or keep the current phase (action = 0).
    
    The goal is to minimize the overall number of vehicles waiting.
    """
    def __init__(self):
        super(TrafficEnv, self).__init__()
        
        # Define the observation space: 4 lanes, each with a vehicle count range of 0 to 100
        self.observation_space = spaces.Box(low=0, high=100, shape=(4,), dtype=np.float32)
        
        # Define the action space: 0 = maintain current signal, 1 = change the signal phase
        self.action_space = spaces.Discrete(2)
        
        # Initialize state variables
        self.state = None
        self.time_step = 0
        self.max_time_steps = 50  # Episode ends after max_time_steps
        
        # Optional: Set random seed for reproducibility
        self.seed()
    
    def seed(self, seed=None):
        """
        Set the random seed for reproducibility.
        """
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def reset(self):
        """
        Resets the environment to an initial state.
        Returns:
            numpy.ndarray: Initial state array (vehicle counts for 4 lanes).
        """
        # Initialize vehicle counts with random numbers between 20 and 60 for each lane
        self.state = np.random.randint(20, 60, size=(4,)).astype(np.float32)
        self.time_step = 0
        return self.state

    def step(self, action):
        """
        Advance the simulation by one time step given an action.
        
        Args:
            action (int): Action chosen by the agent (0: maintain phase, 1: change phase).
        
        Returns:
            state (np.array): New state of the environment.
            reward (float): Reward obtained during this step.
            done (bool): Whether the episode has ended.
            info (dict): Additional information for debugging.
        """
        # Simulate effect of the chosen action:
        # If the action is to change the traffic signal, assume the intersection is "cleared"
        if action == 1:
            # Clear vehicles by reducing counts by a random amount on all lanes (simulate passing of vehicles)
            reduction = np.random.randint(5, 15, size=(4,))
            self.state = np.maximum(self.state - reduction, 0)
        else:
            # If no change, assume some vehicles accumulate (simulate incoming traffic)
            increment = np.random.randint(0, 10, size=(4,))
            self.state = self.state + increment

        # Clip state values to ensure they remain within valid bounds
        self.state = np.clip(self.state, 0, 100)
        
        # Calculate reward: negative sum of vehicles (the goal is to minimize waiting vehicles)
        reward = -np.sum(self.state)
        
        # Update time step and check for episode termination
        self.time_step += 1
        done = self.time_step >= self.max_time_steps

        # Additional information (can be extended for debugging)
        info = {"time_step": self.time_step, "vehicle_counts": self.state.copy()}
        
        return self.state, reward, done, info

    def render(self, mode="human"):
        """
        Render the current state of the environment (here, simply printing the state).
        """
        print(f"Time Step: {self.time_step} | Vehicle Counts (N, E, S, W): {self.state}")

if __name__ == "__main__":
    # Testing the Traffic Environment independently
    env = TrafficEnv()
    state = env.reset()
    print("Initial State:", state)
    
    for step_num in range(10):
        action = env.action_space.sample()  # Random action for demonstration
        state, reward, done, info = env.step(action)
        print(f"\nStep {step_num + 1}:")
        print(f"Action Taken: {action}")
        print(f"New State: {state}")
        print(f"Reward: {reward}")
        print(f"Done: {done}")
        env.render()
        if done:
            break
