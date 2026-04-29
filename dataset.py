
import scipy.io as sio
import numpy as np
import tensorflow as tf


def get_BCIIV_data_transfer_learning(datasetName, dataPath,  nTargetSub):
    '''
    读取数据集
     param
        datasetName:    数据集名称
        dataPath:       数据集地址
        nTargetSub:     目标受试者编号
        num_subjects:   受试者总人数
        is_standard:    是否EA
    '''

    # 采样时间点为A:1.5-6S，B:25-7
    fs = 250          # sampling rate
    if datasetName == 'A':
        t1 = int(1.5 * fs)  # start time_point
        t2 = int(6 * fs)  # end time_point
    elif datasetName == 'B':
        t1 = int(2.5 * fs)  # start time_point
        t2 = int(7 * fs)  # end time_point
    # 一个采样周期，的采样时间点数
    T = t2-t1         # length of the MI trial (samples or time_points)

    # 从数据集中读取数据
    source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label = Load_BCIIV_data_transfer_learing_LOSO(datasetName=datasetName, path=dataPath, targetSub=nTargetSub)
    n_trials, n_channels, _ = source_data.shape

    # 转换源域数据
    # A拿到1.5s到6s的数据，并且进行reshape
    # B拿到2.5s到7s的数据，并且进行reshape
    source_data = source_data[:, :, t1:t2].reshape(n_trials, 1, n_channels, T)
    # 将类别标签转化为二进制
    source_label_onehot = (source_label-1).astype(int)
    source_label_onehot = tf.keras.utils.to_categorical (source_label_onehot)

    # 转换目标域测试数据
    n_trials, n_channels, _ = target_train_data.shape
    target_train_data = target_train_data[:, :, t1:t2].reshape(n_trials, 1, n_channels, T)
    target_train_label_onehot = (target_train_label-1).astype(int)
    target_trian_label_onehot = tf.keras.utils.to_categorical(target_train_label_onehot)

    # Prepare testing data
    n_trials, n_channels, _ = target_test_data.shape
    target_test_data = target_test_data[:, :, t1:t2].reshape(n_trials, 1, n_channels, T)
    target_test_label_onehot = (target_test_label-1).astype(int)
    target_test_label_onehot = tf.keras.utils.to_categorical(target_test_label_onehot)

    # 转换一下实验数据类型
    source_data = source_data.astype(np.float32)
    target_train_data = target_train_data.astype(np.float32)
    target_test_data = target_test_data.astype(np.float32)

    #TODO:在这里加EA处理
    # Prepare training data
    # EA处理

    #TODO:在这里加EA处理
    # Standardize the data
    #if (is_standard == True):
    #    X_train, X_test = standardize_data(X_train, X_test, N_ch)

    return source_data, source_label_onehot, target_train_data, target_trian_label_onehot, target_test_data, target_test_label_onehot


def get_HighGamma_data_transfer_learning(datasetName='HighGamma', dataPath='',  nTargetSub=1):
    '''
    读取数据集
     param
        datasetName:    数据集名称
        dataPath:       数据集地址
        nTargetSub:     目标受试者编号
        num_subjects:   受试者总人数
        is_standard:    是否EA
    '''

    T = 1125

    # 从数据集中读取数据
    source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label = Load_HighGamma_data_transfer_learing_LOSO(datasetName=datasetName, path=dataPath, targetSub=nTargetSub)
    n_trials, n_channels, _ = source_data.shape

    # 转换源域数据
    # A拿到1.5s到6s的数据，并且进行reshape
    # B拿到2.5s到7s的数据，并且进行reshape
    source_data = source_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    # 将类别标签转化为二进制
    source_label_onehot = tf.keras.utils.to_categorical (source_label)

    # 转换目标域测试数据
    n_trials, n_channels, _ = target_train_data.shape
    target_train_data = target_train_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    target_trian_label_onehot = tf.keras.utils.to_categorical(target_train_label)

    # Prepare testing data
    n_trials, n_channels, _ = target_test_data.shape
    target_test_data = target_test_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    target_test_label_onehot = tf.keras.utils.to_categorical(target_test_label)

    # 转换一下实验数据类型
    source_data = source_data.astype(np.float32)
    target_train_data = target_train_data.astype(np.float32)
    target_test_data = target_test_data.astype(np.float32)

    #TODO:在这里加EA处理
    # Prepare training data
    # EA处理

    #TODO:在这里加EA处理
    # Standardize the data
    #if (is_standard == True):
    #    X_train, X_test = standardize_data(X_train, X_test, N_ch)

    return source_data, source_label_onehot, target_train_data, target_trian_label_onehot, target_test_data, target_test_label_onehot


def get_OpenBMI_data_transfer_learning(datasetName='OpenBMI', dataPath='',  nTargetSub=1):
    '''
    读取数据集
     param
        datasetName:    数据集名称
        dataPath:       数据集地址
        nTargetSub:     目标受试者编号
        num_subjects:   受试者总人数
        is_standard:    是否EA
    '''

    # 时间点数
    T = 250
    np_source_data = []
    source_label = []
    np_target_train_data = []
    target_train_label = []
    np_target_test_data = []
    target_test_label = []

    # 逐个获得受试者数据
    for sub in range(0, 54):
        matObj = sio.loadmat(dataPath + 'S' + str(sub + 1) + '.mat')
        matObj_x = matObj['x']  # [62, 250, 400]
        matObj_x = np.transpose(matObj_x, (2, 0, 1))
        matObj_y = matObj['y']  # [400, 1]
        matObj_y = np.squeeze(matObj_y)
        if sub + 1 == nTargetSub:  # 目标受试者
            n_sample = len(matObj_y)
            np_target_train_data = matObj_x[:n_sample // 2, :, :]
            target_train_label = matObj_y[:n_sample // 2]
            np_target_test_data = matObj_x[n_sample // 2:, :, :]
            target_test_label = matObj_y[n_sample // 2:]
        else:
            if np_source_data == []:
                np_source_data = matObj_x
                source_label = matObj_y
            else:
                np_source_data = np.concatenate((np_source_data, matObj_x), axis=0, dtype=np.float32)
                source_label = np.concatenate((source_label, matObj_y), axis=0)

    n_trials, n_channels, _ = np_source_data.shape

    # 转换源域数据
    np_source_data = np_source_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    # 将类别标签转化为tensor
    source_label = tf.keras.utils.to_categorical (source_label)

    # 转换目标域训练数据
    n_trials, n_channels, _ = np_target_train_data.shape
    np_target_train_data = np_target_train_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    target_train_label = tf.keras.utils.to_categorical(target_train_label)

    # Prepare testing data
    n_trials, n_channels, _ = np_target_test_data.shape
    np_target_test_data = np_target_test_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    target_test_label = tf.keras.utils.to_categorical(target_test_label)

    # 转换一下实验数据类型
    np_source_data = np_source_data.astype(np.float32)
    np_target_train_data = np_target_train_data.astype(np.float32)
    np_target_test_data = np_target_test_data.astype(np.float32)

    return (np_source_data, source_label,
            np_target_train_data, target_train_label,
            np_target_test_data, target_test_label)


def get_MI5_1_data_transfer_learning(datasetName='OpenBMI', dataPath='',  nTargetSub=1):
    '''
    读取数据集
     param
        datasetName:    数据集名称
        dataPath:       数据集地址
        nTargetSub:     目标受试者编号
        num_subjects:   受试者总人数
        is_standard:    是否EA
    '''

    # 时间点数
    T = 300
    np_source_data = []
    source_label = []
    np_target_train_data = []
    target_train_label = []
    np_target_test_data = []
    target_test_label = []

    # 逐个获得受试者数据
    for sub in range(0, 5):
        matObj = sio.loadmat(dataPath + 'A' + str(sub + 1) + '.mat')
        matObj_x = matObj['x']  # [118, 300, 280]
        matObj_x = np.transpose(matObj_x, (2, 0, 1))
        matObj_y = matObj['y']  # [280, 1]
        matObj_y = np.squeeze(matObj_y)
        if sub + 1 == nTargetSub:  # 目标受试者
            n_sample = len(matObj_y)
            target_train_index = sio.loadmat('./data/MI5-1/MI5_1_target_train_index.mat')['MI5_1_target_train_index'][
                sub]
            target_test_mask = np.ones(n_sample, dtype=bool)
            target_test_mask[target_train_index] = False

            np_target_train_data = matObj_x[target_train_index]
            target_train_label = matObj_y[target_train_index]
            np_target_test_data = matObj_x[target_test_mask]
            target_test_label = matObj_y[target_test_mask]
        else:
            if np_source_data == []:
                np_source_data = matObj_x
                source_label = matObj_y
            else:
                np_source_data = np.concatenate((np_source_data, matObj_x), axis=0, dtype=np.float32)
                source_label = np.concatenate((source_label, matObj_y), axis=0)

    n_trials, n_channels, _ = np_source_data.shape

    # 转换源域数据
    np_source_data = np_source_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    # 将类别标签转化为tensor
    source_label = (source_label-1).astype(int)
    source_label = tf.keras.utils.to_categorical(source_label)

    # 转换目标域训练数据
    n_trials, n_channels, _ = np_target_train_data.shape
    np_target_train_data = np_target_train_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    target_train_label = (target_train_label - 1).astype(int)
    target_train_label = tf.keras.utils.to_categorical(target_train_label)

    # Prepare testing data
    n_trials, n_channels, _ = np_target_test_data.shape
    np_target_test_data = np_target_test_data[:, :, :].reshape(n_trials, 1, n_channels, T)
    target_test_label = (target_test_label - 1).astype(int)
    target_test_label = tf.keras.utils.to_categorical(target_test_label)

    # 转换一下实验数据类型
    np_source_data = np_source_data.astype(np.float32)
    np_target_train_data = np_target_train_data.astype(np.float32)
    np_target_test_data = np_target_test_data.astype(np.float32)

    return (np_source_data, source_label,
            np_target_train_data, target_train_label,
            np_target_test_data, target_test_label)


def Load_BCIIV_data_transfer_learing_LOSO(datasetName, path, targetSub):
    '''
    读取数据集
     param
        datasetName:    数据集名称
        path:           数据集地址
        targetSub:      目标受试者编号
    '''
    source_data = []
    source_label = []
    target_train_data = []
    target_train_label = []
    target_test_data = []
    target_test_label = []

    # 逐个获得受试者数据
    for sub in range(0,9):
        # path = data_path+'s' + str(sub+1) + '/'
        XTrain, YTrain = Load_data_form_set(datasetName, path, sub+1, bIstraining=True)
        XTest, YTest = Load_data_form_set(datasetName, path, sub+1, bIstraining=False)

        if sub+1 == targetSub:  # 目标受试者
            target_train_data = XTrain
            target_train_label = YTrain
            target_test_data = XTest
            target_test_label = YTest
        else:
            if source_data == []:
                source_data = XTrain
                source_data = np.concatenate((source_data, XTest), axis=0)
                source_label = YTrain
                source_label = np.concatenate((source_label, YTest), axis=0)
            else:
                source_data = np.concatenate((source_data, XTrain), axis=0)
                source_data = np.concatenate((source_data, XTest), axis=0)
                source_label = np.concatenate((source_label, YTrain), axis=0)
                source_label = np.concatenate((source_label, YTest), axis=0)
            
    return source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label


def Load_HighGamma_data_transfer_learing_LOSO(datasetName='HighGamma', path='', targetSub=1):
    '''
    读取数据集
     param
        datasetName:    数据集名称
        path:           数据集地址
        targetSub:      目标受试者编号
    '''
    source_data = []
    source_label = []
    target_train_data = []
    target_train_label = []
    target_test_data = []
    target_test_label = []

    # 逐个获得受试者数据
    for sub in range(0, 14):
        matObj = sio.loadmat(path + 's_' + str(sub + 1) + '.mat')
        matObj_x = matObj['x']  # [479, 44, 1125]
        matObj_y = matObj['y'][0]  # [479]
        if sub + 1 == targetSub:  # 目标受试者
            n_sample = len(matObj_y)
            target_train_data = matObj_x[:n_sample // 2, :, :]
            target_train_label = matObj_y[:n_sample // 2]
            target_test_data = matObj_x[n_sample // 2:, :, :]
            target_test_label = matObj_y[n_sample // 2:]
        else:
            if source_data == []:
                source_data = matObj_x
                source_label = matObj_y
            else:
                source_data = np.concatenate((source_data, matObj_x), axis=0, dtype=np.float32)
                source_label = np.concatenate((source_label, matObj_y), axis=0)


    return source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label


def Load_data_form_set(datasetName, path, targetSub, bIstraining, all_trials=True):
    '''
    读取数据集
     param
        datasetName:    数据集名称
        path:           数据集地址
        targetSub:      目标受试者编号
        bIstraining:    是否为训练集
        all_trials: bool
            if True, load all trials
            if False, ignore trials with artifacts
    '''
    # Define MI-trials parameters
    n_channels, n_tests, window_Length, dataPath = GetParamFromDatasetName(datasetName, path)

    class_return = np.zeros(n_tests)
    data_return = np.zeros((n_tests, n_channels, window_Length))

    NO_valid_trial = 0  # 统计有效trial
    if bIstraining:
        matObj = sio.loadmat(dataPath + str(targetSub) + 'T.mat')
    else:
        matObj = sio.loadmat(dataPath + str(targetSub) + 'E.mat')

    matObj_data = matObj['data']                # 拿到matlab返回对象中的data字段
    for nSession in range(0,matObj_data.size):  # 一次循环一个session
        matObj_data1 = matObj_data[0,nSession]  # 得到[1，1]，带有[[()]]
        matObj_data2 = [matObj_data1[0,0]]      # 得到一个好几个数组的list，带有[()]
        matObj_data3 = matObj_data2[0]          # 最外层减去[]，剩一个元组()，里面包含8个array数组
        X 		     = matObj_data3[0]          # [29683, 25]对应每个通道的时间点
        X_trial 	 = matObj_data3[1]          # [., 1]代表每次动作的开始时间
        Y 		     = matObj_data3[2]          # [., 1]代表每次动作的标签
        a_artifacts  = matObj_data3[5]          # [., 1]代表每次动作的artifacts ？？？

        for trial in range(0,X_trial.size):
            if(a_artifacts[trial] != 0 and not all_trials):
                continue
            # 读取一次实验样本，data_return[实验编号，通道编号，时间点数据]
            data_return[NO_valid_trial,:,:] = np.transpose(X[int(X_trial[trial]):(int(X_trial[trial])+window_Length),:n_channels])
            class_return[NO_valid_trial] = int(Y[trial])
            NO_valid_trial += 1

    return data_return[0:NO_valid_trial,:,:], class_return[0:NO_valid_trial]

def GetParamFromDatasetName(datasetName, dataPath):
    '''
    读取数据集
    param
    datasetName:    数据集名称
    dataPath:       数据集地址
    '''
    fs = 250          # sampling rate
    if datasetName == 'A':
        # t1 = int(1.5 * fs)  # start time_point
        # t2 = int(6 * fs)  # end time_point
        # T = t2-t1         # length of the MI trial (samples or time_points)
        n_channels = 22
        n_tests = 6*48
        window_Length = 7*fs 	
    elif datasetName == 'B':
        n_channels = 3
        n_tests = 6*48*2    # 样本数不定，开的足够容纳就行 
        window_Length = 7*fs
    elif datasetName == 'HighGamma':
        n_channels = 44
        n_tests = 6 * 48 * 2  # 样本数不定，开的足够容纳就行
        window_Length = 7 * fs
    else:
        print('Error: datasetName is not A or B')

    dataPath = dataPath + datasetName + '0'

    return n_channels, n_tests, window_Length, dataPath



def Load_HighGamma_data_form_set(datasetName='HighGamma', path='', targetSub=1, bIsTraining=True, all_trials=True):
    """
    读取数据集
    :param datasetName:    数据集名称
    :param path:           数据集地址
    :param targetSub:      目标受试者编号
    :param bIsTraining:    是否为训练集
    :param all_trials: bool
                if True, load all trials
                if False, ignore trials with artifacts
    :returns:   data_return:   [样本数, 通道号, 时间窗口]；
                class_return:  [样本标签]
    """
    # 获得指定编号受试者
    matObj = sio.loadmat(path + 's_' + str(targetSub) + '.mat')
    matObj_x = matObj['x']  # [479, 44, 1125]
    matObj_y = matObj['y'][0]  # [479]

    n_sample = len(matObj_y)
    np_target_test_data = matObj_x[n_sample // 2:, :, :]
    target_test_label = matObj_y[n_sample // 2:]

    return np_target_test_data, target_test_label

def Load_OpenBMI_data_test_set(datasetName='HighGamma', path='', targetSub=1, bIsTraining=True, all_trials=True):
    """
    读取数据集
    :param datasetName:    数据集名称
    :param path:           数据集地址
    :param targetSub:      目标受试者编号
    :param bIsTraining:    是否为训练集
    :param all_trials: bool
                if True, load all trials
                if False, ignore trials with artifacts
    :returns:   data_return:   [样本数, 通道号, 时间窗口]；
                class_return:  [样本标签]
    """
    # 获得指定编号受试者
    matObj = sio.loadmat(path + 'S' + str(targetSub) + '.mat')
    matObj_x = matObj['x']  # [62, 250, 400]
    matObj_x = np.transpose(matObj_x, (2, 0, 1))
    matObj_y = matObj['y']  # [400, 1]

    n_sample = len(matObj_y)
    np_target_test_data = matObj_x[n_sample // 2:, :, :]
    target_test_label = matObj_y[n_sample // 2:]

    return np_target_test_data, target_test_label

def Load_MI5_1_data_test_set(datasetName='HighGamma', path='', targetSub=1, bIsTraining=True, all_trials=True):
    """
    读取数据集
    :param datasetName:    数据集名称
    :param path:           数据集地址
    :param targetSub:      目标受试者编号
    :param bIsTraining:    是否为训练集
    :param all_trials: bool
                if True, load all trials
                if False, ignore trials with artifacts
    :returns:   data_return:   [样本数, 通道号, 时间窗口]；
                class_return:  [样本标签]
    """
    # 获得指定编号受试者
    matObj = sio.loadmat(path + 'A' + str(targetSub) + '.mat')
    matObj_x = matObj['x']  # [118, 300, 280]
    matObj_x = np.transpose(matObj_x, (2, 0, 1))
    matObj_y = matObj['y']  # [280, 1]

    n_sample = len(matObj_y)
    target_train_index = sio.loadmat('./data/MI5-1/MI5_1_target_train_index.mat')['MI5_1_target_train_index'][
        targetSub - 1]
    target_test_mask = np.ones(n_sample, dtype=bool)
    target_test_mask[target_train_index] = False

    np_target_test_data = matObj_x[target_test_mask]
    target_test_label = matObj_y[target_test_mask]

    return np_target_test_data, target_test_label