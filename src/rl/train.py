import os
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback

# Import the custom Traffic Environment from env.py (located in the same directory)
from env import TrafficEnv

def main():
    # Instantiate the custom traffic environment
    env = TrafficEnv()
    
    # Create the RL model using DQN and an MLP policy
    # The verbose parameter is set to 1 to display training logs
    model = DQN("MlpPolicy", env, verbose=1)
    
    # Define a callback to save a checkpoint every 5000 timesteps
    checkpoint_callback = CheckpointCallback(save_freq=5000, save_path='./models/',
                                             name_prefix='dqn_traffic')
    
    # Train the model: Adjust total_timesteps as needed for your experiments
    print("Starting training...")
    model.learn(total_timesteps=10000, callback=checkpoint_callback)
    print("Training complete.")
    
    # Save the final trained model to the models/ folder
    model_path = os.path.join("models", "traffic_signal_controller")
    model.save(model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()
