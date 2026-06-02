# Smart City Traffic Signal Optimization with Reinforcement Learning

> Dynamic traffic-signal control at an urban intersection, driven by a reinforcement-learning agent and a camera-based vehicle-detection module.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Reinforcement Learning](https://img.shields.io/badge/Reinforcement%20Learning-DQN-FF6F00)
![Simulation](https://img.shields.io/badge/Simulation-Gym%20Environment-25A162)

---

## Problem Statement

Urban road networks lose enormous amounts of time and fuel to congestion at signalized intersections. Traditional traffic lights run on fixed timing plans that cannot react to how traffic actually arrives — they keep a phase green when no one is waiting, or hold cars when a queue is building on the cross street.

The goal of this project is to control a traffic signal *dynamically*, deciding in real time whether to keep the current phase or switch it based on how many vehicles are waiting in each lane.

Reinforcement learning is a natural fit for this kind of problem:

- **Sequential decision-making.** Each signal decision changes the state of the intersection and the situations the controller faces next, so choices must be evaluated over time rather than one at a time.
- **Exploration vs. exploitation.** The agent has to try different switching strategies (exploration) while gradually settling on the ones that keep queues short (exploitation) — exactly the trade-off RL is designed around.
- **No hand-written rules.** Instead of encoding a fixed timing plan, the agent learns a policy directly from a reward signal tied to the objective (fewer waiting vehicles).

## Approach

The implemented system has two parts: a reinforcement-learning controller for the signal, and a computer-vision module that detects and counts vehicles. The intended pipeline is for the detector to feed live vehicle counts into the RL environment's state; in the current code the RL agent is trained against the simulated environment.

### Reinforcement-learning controller

- **Algorithm — DQN.** Training uses **Deep Q-Network (DQN)** from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) with an `MlpPolicy` (`src/rl/train.py`). The model is trained for `total_timesteps=10000`, with a checkpoint saved every 5000 steps and the final model written to `models/traffic_signal_controller`.
- **Environment — custom Gym env (`TrafficEnv`).** A custom `gym.Env` modelling a single four-lane intersection (`src/rl/env.py`):
  - **State / observation** — a `Box(low=0, high=100, shape=(4,))` vector: the vehicle count in each of the four lanes (N, E, S, W). On reset each lane is initialized to a random count between 20 and 60.
  - **Action** — `Discrete(2)`: `0` = maintain the current signal phase, `1` = change the phase.
  - **Reward** — the negative sum of all waiting vehicles (`reward = -sum(state)`), so the agent is rewarded for keeping total queues small.
  - **Dynamics** — changing the phase (action `1`) clears vehicles by a random amount (5–15) per lane; maintaining it (action `0`) lets traffic accumulate by a random amount (0–10) per lane. Counts are clipped to `[0, 100]`.
  - **Episode length** — 50 time steps (`max_time_steps`).

### Vehicle-detection module

- **YOLOv3 via OpenCV DNN (`src/detection/detector.py`).** A `YOLODetector` class loads a YOLOv3 network (`cv2.dnn.readNet`) with COCO class names, runs detection on an input image, applies non-max suppression, and keeps only vehicle classes (`car`, `motorbike`, `bus`, `truck`). It can also draw bounding boxes and labels on the frame. The model weights/config/names are expected under a local `models/` folder and are not included in this repository.

## Results

**Environment characterisation** — two baseline policies were simulated over 100 episodes of 50 steps each to verify the environment behaves correctly and to establish a benchmark for a trained agent.

| Policy | Mean episode reward | Avg waiting vehicles/step |
|---|---|---|
| Random (uniform action sampling) | −3032.2 ± 1854.3 | 60.6 |
| Greedy (switch if any lane > 40 vehicles) | −4837.5 ± 727.6 | 96.7 |

**Key finding:** the naive greedy controller performs *worse* than random action sampling — switching the signal every time any lane exceeds 40 vehicles causes thrashing: the phase changes so frequently that queues never fully clear. This is precisely why a hand-coded rule fails and motivates a learned policy: the agent must discover *when not to switch*, not just when to switch.

**DQN training status:** the DQN training script (`src/rl/train.py`) is implemented using Stable-Baselines3 and runs for 10,000 timesteps. Training results (reward curves, convergence, comparison against the random baseline) were not recorded during development. To reproduce: install the dependencies and run `python src/rl/train.py` — checkpoints are saved to `models/` every 5,000 steps.

> A well-trained DQN agent is expected to achieve higher cumulative reward than the random baseline by learning a switching policy that balances phase changes against queue buildup — the environment's reward structure (negative sum of all waiting vehicles) directly incentivises this behaviour.

## Repository Structure

```
smart-city-traffic-rl/
├── README.md
├── requirements.txt
└── src/
    ├── evaluate_baselines.py   # reproduces the baseline policy benchmarks in Results
    ├── rl/
    │   ├── env.py        # TrafficEnv — custom Gym environment (state/action/reward)
    │   └── train.py      # DQN training loop (Stable-Baselines3, MlpPolicy)
    └── detection/
        └── detector.py   # YOLOv3 vehicle detector (OpenCV DNN)
```

> The original project also contained empty placeholder files for additional modules (an RL agent wrapper, a standalone simulator, detection utilities, a visualization dashboard, and a top-level notebook). They were unimplemented stubs and are omitted here; only the modules with working code are included.

## How to Run

**1. Install dependencies**

```bash
git clone https://github.com/100451211/smart-city-traffic
cd smart-city-traffic
pip install -r requirements.txt
```

**2. Try the environment on its own**

```bash
cd src/rl
python env.py        # runs the TrafficEnv demo with random actions
```

**3. Train the DQN controller**

```bash
cd src/rl
python train.py      # trains DQN for 10,000 timesteps, saves to ./models/
```

**4. Run vehicle detection (optional)**

The detector needs YOLOv3 model files in a local `models/` folder (`yolov3.weights`, `yolov.cfg`, `coco.names`) — these are not included in the repository.

```bash
cd src/detection
python detector.py --image path/to/traffic_image.jpg
```

## Academic Context

Personal project developed alongside a Computer Science degree (Universidad Carlos III de Madrid / NTNU), 2023–24. It explores reinforcement learning for adaptive traffic-signal control together with camera-based vehicle detection.
