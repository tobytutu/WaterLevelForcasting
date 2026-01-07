import pandas as pd

from model import *


def Train_Test(train_data, test_data, timestep, predstep):

    labels = [i + timestep for i in range(predstep)]
    problem_types = ['regression' for i in range(predstep)]
    save_path = '../agModels-predictEducationClass'
    eval_metrics = ['mean_absolute_error' for i in range(predstep)]
    df_train = pd.DataFrame(train_data)
    Tp_train = TabularDataset(df_train)
    missing_labels = [label for label in labels if label not in Tp_train.columns]
    if missing_labels:
        print(f"错误: 训练数据缺少标签列: {missing_labels}")
        print(f"可用列: {list(Tp_train.columns)}")
        return None, None, None, None
    predictor = MultilabelPredictor(labels=labels, problem_types=problem_types, eval_metrics=eval_metrics,
                                    path=save_path)
    predictor.fit(Tp_train)

    train_data_nolab = Tp_train.drop(columns=labels)
    train_obs = Tp_train[labels]
    train_sim = predictor.predict(train_data_nolab)


    df_test = pd.DataFrame(test_data)
    Tp_test = TabularDataset(df_test)
    test_data_nolab = Tp_test.drop(columns=labels)
    test_obs = Tp_test[labels]
    test_sim = predictor.predict(test_data_nolab)


    return train_obs, train_sim, test_obs, test_sim


