import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math

from autogluon.tabular import TabularDataset, TabularPredictor
from autogluon.common.utils.utils import setup_outputdir
from autogluon.core.utils.loaders import load_pkl
from autogluon.core.utils.savers import save_pkl
import os.path
import time

bias = [0.27, -0.069, 0.018, -0.006, -0.069, -0.088, -0.069]
train_station1 = ['huangjin', 'wanqinshaxi', 'sanshanjiao', 'zidong', 'nanhua', 'sanshui', 'makou']
train_station2 = ['huangjin', 'wanqinshaxi', 'sanshanjiao', 'zidong', 'nanhua', 'sanshui', 'makou']
test_stations = ['huangjin', 'wanqinshaxi', 'sanshanjiao', 'zidong', 'nanhua', 'sanshui', 'makou']

Y_start = 2001
Y_end = 2012

predstep = 4


def shape(data, split_pos, **kawrgs):
    Len = len(data)
    pos = np.double(Len) * split_pos
    pos = int(pos)
    return data[: pos], data[pos:]


def cut(data, timestep, predstep):
    cut_data = []
    for i in range(len(data) - timestep - predstep):
        for j in range(i, i + timestep):
            cut_data.append(data[j])
        cut_data.append(data[i + timestep + predstep])
    cut_data = np.array(cut_data)
    cut_data = cut_data.reshape(-1, timestep + 1)
    return cut_data


def dataonboard(station, start, end, b):
    data_value = []
    for i in range(start, end + 1):
        IO = 'waterlevel\\' + station + '\\' + station + str(i) + '.xls'
        for sheets in range(12):
            df = pd.read_excel(io=IO, sheet_name=sheets)
            col = df.columns.values.tolist()

            try:
                for j in range(2, len(df[col[2]])):
                    if (math.isnan(df[col[2]][j])): continue
                    data_value.append(df[col[2]][j])

            except:
                print('{}年{}月数据有问题'.format(i, sheets + 1))

    data_value = np.array(data_value)
    data_value = data_value + b

    return data_value


def Train_Test(train_data, timestep, predstep, target_station, idx):
    label = timestep
    df_train = pd.DataFrame(train_data)
    Tp_train = TabularDataset(df_train)
    save_path = '../agModels-predictEducationClass'
    predictor = TabularPredictor(label=label,
                                 path=save_path)
    predictor.fit(Tp_train)

    data3 = dataonboard(target_station, Y_start, Y_end, bias[idx])
    useless, test_data = shape(data3, 0.8)
    test_cutdata = cut(test_data, timestep, predstep)
    df_test = test_cutdata
    Tp_test = TabularDataset(df_test)
    test_data_nolab = Tp_test.drop(columns=label)
    test_obs = Tp_test[label]
    test_sim = predictor.predict(test_data_nolab)
    test_sim = np.array(test_sim)
    test_obs = np.array(test_obs)
    test_sim = np.array(test_sim)
    test_obs = test_obs.flatten()
    test_sim = test_sim.flatten()

    np.savetxt('transfer selection result/{}-{}-{}-sim.txt'.format(station1, station2, target_station), test_sim, delimiter=' ',
                  fmt='%.3f')
    np.savetxt('transfer selection result/{}-{}-{}-obs.txt'.format(station1, station2, target_station), test_obs, delimiter=' ',
                  fmt='%.3f')
idxi = 0
idxj = 0
for station1 in train_station1:
    idxj = 0
    for station2 in train_station2:
        timestep = predstep * 2
        data1 = dataonboard(station1, Y_start, Y_end, bias[idxi])
        data2 = dataonboard(station2, Y_start, Y_end, bias[idxj])
        train_data1, useless = shape(data1, 0.8)
        train_data2, useless = shape(data2, 0.8)

        train_cutdata1 = cut(train_data1, timestep, predstep)
        train_cutdata2 = cut(train_data2, timestep, predstep)

        train_data = np.append(train_cutdata1, train_cutdata2, axis=0)
        idx = 0
        for station3 in test_stations:
            Train_Test(train_data, timestep, predstep, station3, idx)
            idx = idx + 1
        idxj = idxj + 1
    idxi = idxi + 1



