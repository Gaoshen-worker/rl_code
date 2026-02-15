import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.distributions import Normal
from collections import deque
import random
import torch.nn.functional as F

env = gym.make("Pendulum-v1", render_mode=None, g=9.81)

class Sac_Actor_Network(nn.Module):

    def __init__(self):
        super(Sac_Actor_Network,self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(3,128),
            nn.ReLU()
        )
        self.hidden2 = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU()
        )
        self.mu = nn.Linear(128,1)
        self.std = nn.Linear(128,1)
        
    def forward(self,x):
        x1=self.hidden1(x)
        x2=self.hidden2(x1)
        mu = self.mu(x2)
        std = F.softplus(self.std(x2))
        return mu , std
    
    def sample(self, state):

        mu, std = self.forward(state)
        normal = Normal(mu, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * 2 
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - y_t.pow(2))
        return action, log_prob, y_t

class Sac_Critic_Network(nn.Module):

    def __init__(self):
        super(Sac_Critic_Network,self).__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(4,128),
            nn.ReLU()
        )
        self.hidden2 = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU()
        )
        self.actionvalue_output = nn.Linear(128,1)

        self.hidden3 = nn.Sequential(
            nn.Linear(4,128),
            nn.ReLU()
        )
        self.hidden4 = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU()
        )
        self.actionvalue_output2 = nn.Linear(128,1)

    def forward(self,x):
        x1=self.hidden1(x)
        x2=self.hidden2(x1)
        actionvalue=self.actionvalue_output(x2)

        x3=self.hidden3(x)
        x4=self.hidden4(x3)
        actionvalue2=self.actionvalue_output2(x4)

        return actionvalue , actionvalue2
    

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
        discount_factor: float,
        tau:float,
        ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = env
        self.actornet = Sac_Actor_Network().to(self.device)
        self.criticnet = Sac_Critic_Network().to(self.device)
        self.criticnet_target = Sac_Critic_Network().to(self.device) 
        self.criticnet_target.load_state_dict(self.criticnet.state_dict())
        self.actornet.to(self.device)
        self.criticnet.to(self.device)
        self.criticnet_target.to(self.device)
        self.actor_optimizer = Adam(self.actornet.parameters(), lr=actor_learning_rate)
        self.critic_optimizer = Adam(self.criticnet.parameters(), lr=critic_learning_rate)
        self.discount_factor = discount_factor
        self.training_error = []
        self.target_entropy = -float(env.action_space.shape[0])
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = Adam([self.log_alpha], lr=actor_learning_rate)
        self.buffer = ReplayBuffer(10000)
        self.batch_size = 256
        self.tau = tau

    def get_action(self, obs):
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
                action, _, _ = self.actornet.sample(obs_tensor)
        return action.cpu().numpy()[0]
    
    def update(self):
        if len(self.buffer) < self.batch_size:
            return
        obs, action, reward, next_obs, done = self.buffer.sample_deque(self.batch_size)
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
        action_tensor = torch.tensor(action, dtype=torch.float32, device=self.device).view(-1, 1)
        reward_tensor = torch.tensor(reward, dtype=torch.float32, device=self.device).view(-1, 1)
        next_obs_tensor = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
        done_tensor = torch.tensor(done, dtype=torch.float32, device=self.device).view(-1, 1)

        with torch.no_grad():
            next_action, next_log_prob , _ = self.actornet.sample(next_obs_tensor)
            target_q1 , target_q2 = self.criticnet_target(torch.cat([next_obs_tensor,next_action],dim=1))
            target_q = torch.min(target_q1,target_q2) - torch.exp(self.log_alpha) * next_log_prob
            target_value = reward_tensor + (1 - done_tensor) * self.discount_factor * target_q

        current_q1 , current_q2 = self.criticnet(torch.cat([obs_tensor,action_tensor],dim=1))
        critic_loss = F.mse_loss(current_q1,target_value) + F.mse_loss(current_q2,target_value)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        new_action , log_prob , _ = self.actornet.sample(obs_tensor)
        q1_new , q2_new = self.criticnet(torch.cat([obs_tensor,new_action],dim=1))
        q_new = torch.min(q1_new,q2_new)

        actor_loss = (torch.exp(self.log_alpha) * log_prob - q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        for target_param, param in zip(self.criticnet_target.parameters(), self.criticnet.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

agent = Ddpg_Pendulumv1_Agent(
    env=env,
    actor_learning_rate=3e-4,
    critic_learning_rate=3e-4,
    discount_factor=0.99,
    tau=0.005
)

num_episodes = 50
for episode in range(num_episodes):
    obs, info = env.reset()
    done = False
    total_reward = 0
    while not done:
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated        
        agent.buffer.Input_deque(obs, action, reward, next_obs, done)
        agent.update()       
        obs = next_obs
        total_reward += reward
        
    print(f"Episode: {episode}, Reward: {total_reward:.2f}, Alpha: {agent.log_alpha.exp().item():.3f}")

env.close()