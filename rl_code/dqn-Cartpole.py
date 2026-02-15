import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from collections import deque
import random
env = gym.make("CartPole-v1", render_mode="human")

class DNQ_Qvalue_Network(nn.Module):
    def __init__(self):
        super(DNQ_Qvalue_Network,self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(4,128),
            nn.ReLU()
        )
        self.hidden2 = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU()
        )
        self.actionvalue_output = nn.Linear(128,2)
    def forward(self,x):
        x1=self.hidden1(x)
        x2=self.hidden2(x1)
        actionvalue=self.actionvalue_output(x2)
        return actionvalue

class ReplayBuffer:
    def __init__(self,num):
        self.deque = deque(maxlen=num)
    def Input_deque(self,obs,action,reward,next_obs,done):
        self.deque.append((obs,action,reward,next_obs,done))
    def sample_deque(self,batchsize):
        state, action, reward, next_state ,done = zip(*random.sample(self.deque, batchsize))
        return np.array(state), action, reward, np.array(next_state) , done
    def __len__(self):
        return len(self.deque)

class Dqn_CartPolev1_Agent:
    def __init__(
        self,
        env:gym.Env,
        learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        discount_factor: float,
        ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = env
        self.policynet=DNQ_Qvalue_Network()
        self.targetnet=DNQ_Qvalue_Network()
        self.targetnet.load_state_dict(self.policynet.state_dict())
        self.policynet.to(self.device)
        self.targetnet.to(self.device)
        self.lr = learning_rate
        self.optimizer = Adam(self.policynet.parameters(), lr=learning_rate)
        self.discount_factor = discount_factor
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        self.training_error = []
        self.buffer = ReplayBuffer(10000)
        self.batch_size = 64
    def get_action(self, obs):
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            obs_tensor=torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                q_value=self.policynet(obs_tensor)
            return q_value.max(1)[1].item() 
    def update(self):
        if len(self.buffer) < self.batch_size:
            return
        obs, action, reward, next_obs, done = self.buffer.sample_deque(self.batch_size)
        obs_tensor=torch.tensor(obs, dtype=torch.float32, device=self.device)
        next_tensor=torch.tensor(next_obs, dtype=torch.float32, device=self.device)
        action_tensor = torch.tensor(action, dtype=torch.long, device=self.device).unsqueeze(1)
        reward_tensor = torch.tensor(reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        done_tensor = torch.tensor(done, dtype=torch.float32,device=self.device).unsqueeze(1)
        q_value = self.policynet(obs_tensor).gather(1, action_tensor)

        with torch.no_grad():
            nextmax_q_value=self.targetnet(next_tensor).max(1)[0].unsqueeze(1)
            target_q_value = reward_tensor + self.discount_factor * nextmax_q_value* (1 - done_tensor)
        Mesloss = nn.MSELoss()
        loss=Mesloss(q_value,target_q_value)
        self.optimizer.zero_grad() 
        loss.backward()            
        self.optimizer.step()
    def decay_epsilon(self):
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)

agent=Dqn_CartPolev1_Agent(env=env,
    learning_rate=0.0001,
    initial_epsilon=0.1,
    epsilon_decay=0.0001, 
    final_epsilon=0.01,
    discount_factor=0.98)
num_episodes = 10000
target_update_num=10
for episode in range(num_episodes):
    obs, info = env.reset()
    done = False
    total_reward = 0
    while not done:
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated # or truncated
        agent.buffer.Input_deque(obs, action, reward, next_obs, done)
        agent.update()
        obs = next_obs
        total_reward += reward
    agent.decay_epsilon()
    if episode % target_update_num == 0:
        agent.targetnet.load_state_dict(agent.policynet.state_dict())
    if episode % 10 == 0:
        print(f"Episode: {episode}, Reward: {total_reward}, Epsilon: {agent.epsilon:.2f}")
env.close()


