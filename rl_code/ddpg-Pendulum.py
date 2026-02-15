import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from collections import deque
import random

env = gym.make("Pendulum-v1", render_mode=None, g=9.81)

class Ddpg_Actor_Network(nn.Module):
    def __init__(self):
        super(Ddpg_Actor_Network,self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(3,128),
            nn.ReLU()
        )
        self.hidden2 = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU()
        )
        self.action_output = nn.Linear(128,1)
    def forward(self,x):
        x1=self.hidden1(x)
        x2=self.hidden2(x1)
        x3=self.action_output(x2)
        action=torch.tanh(x3)
        return action*2
    
class Ddpg_Critic_Network(nn.Module):
    def __init__(self):
        super(Ddpg_Critic_Network,self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(4,128),
            nn.ReLU()
        )
        self.hidden2 = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU()
        )
        self.actionvalue_output = nn.Linear(128,1)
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
        return np.array(state), np.array(action), np.array(reward), np.array(next_state) , np.array(done)
    def __len__(self):
        return len(self.deque)
    
class Ddpg_Pendulumv1_Agent:
    def __init__(
        self,
        env:gym.Env,
        actor_learning_rate: float,
        critic_learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        discount_factor: float,
        tau:float,
        ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = env
        self.actornet=Ddpg_Actor_Network()
        self.actornet_target=Ddpg_Actor_Network()
        self.criticnet=Ddpg_Critic_Network()
        self.criticnet_target=Ddpg_Critic_Network()
        self.actornet_target.load_state_dict(self.actornet.state_dict())
        self.criticnet_target.load_state_dict(self.criticnet.state_dict())
        self.actornet.to(self.device)
        self.actornet_target.to(self.device)
        self.criticnet.to(self.device)
        self.criticnet_target.to(self.device)
        self.actor_optimizer = Adam(self.actornet.parameters(), lr=actor_learning_rate)
        self.critic_optimizer = Adam(self.criticnet.parameters(), lr=critic_learning_rate)
        self.discount_factor = discount_factor
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        self.training_error = []
        self.buffer = ReplayBuffer(10000)
        self.batch_size = 128
        self.tau = tau
    def get_action(self, obs):       
        obs_tensor=torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action=self.actornet(obs_tensor)
        action = action.cpu().numpy()[0]+np.random.normal(0, self.epsilon)
        action= np.clip(action,min=-2,max=2)
        return action
    def update(self):
        if len(self.buffer) < self.batch_size:
            return
        obs, action, reward, next_obs, done = self.buffer.sample_deque(self.batch_size)
        obs_tensor=torch.tensor(obs, dtype=torch.float32, device=self.device)
        next_obs_tensor=torch.tensor(next_obs, dtype=torch.float32, device=self.device)
        action_tensor = torch.tensor(action, dtype=torch.float32, device=self.device).view(-1, 1)
        reward_tensor = torch.tensor(reward, dtype=torch.float32, device=self.device).view(-1, 1)
        done_tensor = torch.tensor(done, dtype=torch.float32,device=self.device).view(-1, 1)
        with torch.no_grad():
            next_action = self.actornet_target(next_obs_tensor)
            target_obs_action=torch.cat([next_obs_tensor,next_action],dim=1)
            target_q=self.criticnet_target(target_obs_action)
            target_value= reward_tensor + self.discount_factor*target_q*(1-done_tensor)
        current_obs_action=torch.cat([obs_tensor,action_tensor],dim=1)
        current_q = self.criticnet(current_obs_action)
        critic_loss = nn.MSELoss()(current_q, target_value)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        pred_action = self.actornet(obs_tensor)
        actor_loss = -self.criticnet(torch.cat([obs_tensor,pred_action],dim=1)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        for param, target_param in zip(self.actornet.parameters(), self.actornet_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)      
        for param, target_param in zip(self.criticnet.parameters(), self.criticnet_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

agent=Ddpg_Pendulumv1_Agent(env=env,
    actor_learning_rate=1e-4,
    critic_learning_rate=1e-3,
    initial_epsilon=0.1,
    epsilon_decay=0.0002, 
    final_epsilon=0.0,
    discount_factor=0.99,
    tau=0.005)
num_episodes = 50
step_t = 0
train_interval = 32
for episode in range(num_episodes):
    obs, info = env.reset()
    done = False
    total_reward = 0
    while not done:
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        step_t += 1
        done = terminated or truncated
        agent.buffer.Input_deque(obs, action, reward, next_obs, done)
        if step_t % train_interval:
            agent.update()
        obs = next_obs
        total_reward += reward
    agent.epsilon = max(agent.final_epsilon, agent.epsilon - agent.epsilon_decay)
    if episode % 10 == 0:
        print(f"Episode: {episode}, Reward: {total_reward}, Epsilon: {agent.epsilon:.2f}")
env.close()

eval_env = gym.make("Pendulum-v1", render_mode="human")
agent.epsilon = 0.0 
for episode in range(5):
    obs, info = eval_env.reset()
    done = False
    total_reward = 0   
    while not done:
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
        obs = next_obs
        total_reward += reward
    print(f"Test Episode: {episode}, Reward: {total_reward:.2f}")
eval_env.close()