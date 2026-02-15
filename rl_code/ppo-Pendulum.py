import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F
import torch.distributions

env = gym.make("Pendulum-v1", render_mode=None)

class Ppo_Actor_Network(nn.Module):

    def __init__(self):
        super(Ppo_Actor_Network,self).__init__()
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
        mu = torch.tanh(self.mu(x2))
        std = F.softplus(self.std(x2))
        return mu , std
    
class Ppo_Critic_Network(nn.Module):

    def __init__(self):
        super(Ppo_Critic_Network,self).__init__()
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

class RollBuffer:

    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.dones[:]
        del self.values[:]

    def add(self, state, action, logprob, reward, done, value):
        self.states.append(state)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

class Ppo_Pendulumv1_Agent:

    def __init__(
        self,
        env:gym.Env,
        actor_learning_rate: float,
        critic_learning_rate: float,
        lam: float,
        clip: float,
        epoch: int,
        gamma: float,
        ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = env
        self.actornet=Ppo_Actor_Network()
        self.criticnet=Ppo_Critic_Network()
        self.actornet.to(self.device)
        self.criticnet.to(self.device)
        self.actor_optimizer = Adam(self.actornet.parameters(), lr=actor_learning_rate)
        self.critic_optimizer = Adam(self.criticnet.parameters(), lr=critic_learning_rate)
        self.gamma = gamma
        self.lam = lam
        self.clip = clip
        self.epoch = epoch
        self.training_error = []
        self.batch_size = 128
        self.buffer = RollBuffer()

    def get_action(self, obs):       
        obs_tensor=torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            mu,sigma=self.actornet(obs_tensor)
            dist = torch.distributions.Normal(mu, sigma)
            action = dist.sample()
            value = self.criticnet(obs_tensor)
            log_prob = dist.log_prob(action).sum(dim=-1)
        return action.numpy() , log_prob.numpy() , value.numpy() 
    
    def update(self):
        old_states = torch.tensor(np.array(self.buffer.states), dtype=torch.float32).to(self.device)
        old_actions = torch.tensor(np.array(self.buffer.actions), dtype=torch.float32).to(self.device).view(-1, 1)
        old_logprobs = torch.tensor(np.array(self.buffer.logprobs), dtype=torch.float32).to(self.device).view(-1, 1)
        rewards = self.buffer.rewards
        dones = self.buffer.dones
        values = self.buffer.values
        advantages = []
        returns = []
        gae = 0
        next_value = 0

        for step in reversed(range(len(rewards))):
            delta = rewards[step] + self.gamma * next_value * (1 - dones[step]) - values[step]
            gae = delta + self.gamma * self.lam * (1 - dones[step]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[step])
            next_value = values[step]
        
        advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device).view(-1, 1)
        returns = torch.tensor(returns, dtype=torch.float32).to(self.device).view(-1, 1)


        self.buffer.clear()