import numpy as np
from readin import *
from Train_test import *


bias = [0.27, -0.069, 0.018, -0.006, -0.069, -0.088, -0.069]
start = 2001
end = 2012
predsteps = [4, 8, 12, 16]
stations = ['huangjin', 'wanqinshaxi', 'sanshanjiao', 'zidong', 'nanhua', 'sanshui', 'makou']
idx = 0
for station in stations:
    for predstep in predsteps:
        for stepfactor in range(2, 3):
            timestep = predstep * stepfactor
            raw_data = dataonboard(station, start, end, bias[idx])
            train_data, test_data = cut(timestep, predstep, 0, raw_data)
            train_obs, train_sim, test_obs, test_sim = Train_Test(train_data, test_data, timestep, predstep)
            test_obs.to_excel('Predictions/' + station + '-' + str(timestep) + '-' + str(predstep) + '-test-obs.xlsx')
            test_sim.to_excel('Predictions/' + station + '-' + str(timestep) + '-' + str(predstep) + '-test-sim.xlsx')
    idx = idx + 1