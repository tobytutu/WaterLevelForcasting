import torch
import torch.nn as nn
import numpy as np
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import time

class Lstm(nn.Module):
    def __init__(self, input_size, hidden_size, predstep):
        super(Lstm, self).__init__()
        self.rnn = nn.LSTM(
            input_size = input_size,
            hidden_size = hidden_size,
            num_layers = 3,
            batch_first = False,
        )
        # 增加一个线性层提升表达能力
        self.L1 = nn.Linear(hidden_size, predstep)

    def forward(self, x):
        r_out, (h_n, h_c) = self.rnn(x)  # None 表示 hidden state 会用全0的 state
        # 取最后一个时间步的输出
        out = r_out[-1, :, :]  # 取最后一个时间步
        out = self.L1(out)
        return out

class Myset(Dataset):
    def __init__(self, data, step):
        # 确保数据类型一致
        self.data = torch.from_numpy(data[:, :-step]).float()
        self.label = torch.from_numpy(data[:, -step:]).float()

    def __getitem__(self, index):
        return self.data[index], self.label[index]

    def __len__(self):
        return len(self.data)