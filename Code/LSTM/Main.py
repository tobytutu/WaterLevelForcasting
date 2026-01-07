import numpy as np
from Train_Test import *
from readin import *
from model import *
from torch.utils.data import Dataset, DataLoader






start = 2001
end = 2012
bias = [0.27, -0.069, 0.018, -0.006, -0.069, -0.088, -0.069]
epochs = 150
stations = ['huangjin', 'wanqinshaxi', 'sanshanjiao', 'zidong', 'nanhua', 'sanshui', 'makou']
predsteps = [4, 8, 12, 16]
batch_sizes = [4]
input_size = 1
hidden_sizes = [128]
LR = 0.0001

idx = 0
for station in stations:
    for predstep in predsteps:
        for batch_size in batch_sizes:
            for hidden_size in hidden_sizes:
                for stepfactor in range(2, 3):
                    timestep = predstep * stepfactor
                    raw_data = dataonboard(station, start, end, bias[idx])
                    train_data, test_data = cut(timestep, predstep, 0, raw_data)

                    train_set = Myset(train_data, predstep)
                    test_set = Myset(test_data, predstep)
                    train_loader = DataLoader(train_set, drop_last = True, batch_size = batch_size)
                    test_loader = DataLoader(test_set, drop_last = True, batch_size = batch_size)

                    test_obs, test_sim = Train(train_loader, test_loader, LR, epochs, timestep, predstep, input_size, hidden_size, batch_size)

                    test_obs.to_excel(
                        'Predictions/' + station + '-' + str(timestep) + '-' + str(predstep) + '-' + str(batch_size) + '-' + str(hidden_size) + '-test-obs.xlsx')
                    test_sim.to_excel(
                        'Predictions/' + station + '-' + str(timestep) + '-' + str(predstep) + '-' + str(batch_size) + '-' + str(hidden_size) + '-test-sim.xlsx')
    idx = idx + 1