import numpy as np
import math
import pandas as pd


def dataonboard(station, start, end, b):
    data_value = []

    for i in range(start, end + 1):
        IO = 'D:\\PythonProject\\25\\ESM response\\waterlevel\\' + station + '\\' + station + str(i) + '.xls'
        for sheets in range(12):
            df = pd.read_excel(io = IO, sheet_name = sheets)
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

def cut(timestep, predstep, startsite, data):
    d = data
    Len = len(d)
    train = []
    test = []
    Len = Len - startsite - predstep - timestep + 1
    site = int(Len * 0.8)


    for i in range(site):

        for j in range(timestep):
            train.append(d[i + j])

        for j in range(predstep):
            train.append(d[i + j + timestep + startsite - 1])

    for i in range(site, Len):

        for j in range(timestep):
            test.append(d[i + j])

        for j in range(predstep):
            test.append(d[i + j + timestep + startsite - 1])

    train = np.array(train)
    test = np.array(test)

    train = train.reshape(-1, predstep + timestep)
    test = test.reshape(-1, predstep + timestep)

    return train, test