import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import time
from model import *


def Train(train_loader, test_loader, LR, epochs, timestep, predstep, input_size, hidden_size, batch_size,
          device='cpu'):
    model = Lstm(input_size, hidden_size, predstep)
    model = model.double().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()

        for tx, ty in train_loader:
            tx = tx.double().to(device)
            ty = ty.double().to(device)

            # 调整输入维度
            tx = tx.transpose(0, 1).unsqueeze(-1)

            # 前向传播
            outputs = model(tx)
            outputs = outputs.squeeze()

            # 计算损失
            loss = loss_fn(outputs, ty)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0:
            print(epoch)

    # 最后一次迭代后，计算训练集和测试集的观测值和模拟值
    model.eval()

    test_obs_data = []
    test_sim_data = []

    with torch.no_grad():
        # 计算测试集
        for batch_idx, (tx, ty) in enumerate(test_loader):
            tx = tx.double().to(device)
            ty = ty.double().to(device)

            tx_reshaped = tx.transpose(0, 1).unsqueeze(-1)
            outputs = model(tx_reshaped)
            outputs = outputs.squeeze()

            # 获取当前批次的数据
            obs_np = ty.cpu().numpy()  # 形状: (batch_size, predstep)
            sim_np = outputs.cpu().numpy()  # 形状: (batch_size, predstep)

            # 确保数组是二维的
            if obs_np.ndim == 1:
                obs_np = obs_np.reshape(-1, 1)
                sim_np = sim_np.reshape(-1, 1)

            batch_size = obs_np.shape[0]
            predstep = obs_np.shape[1]

            # 将每个样本的每个时间步作为一行添加到对应的列表中
            for i in range(batch_size):
                for t in range(predstep):
                    test_obs_data.append({
                        'batch_idx': batch_idx,
                        'sample_idx': i,
                        'timestep': t,
                        'value': obs_np[i, t]
                    })

                    test_sim_data.append({
                        'batch_idx': batch_idx,
                        'sample_idx': i,
                        'timestep': t,
                        'value': sim_np[i, t]
                    })

    # 创建两个DataFrame
    test_obs_df = pd.DataFrame(test_obs_data)
    test_sim_df = pd.DataFrame(test_sim_data)

    return test_obs_df, test_sim_df