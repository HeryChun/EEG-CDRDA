
import scipy.io as sio
import numpy as np
import tensorflow as tf


def get_data_transfer_learning(datasetName, dataPath,  nTargetSub, is_standard):
    """
        Read data set
        param
           datasetName:
           dataPath:
           nTargetSub:     Target subject number
           num_subjects:   Total number of subjects
           is_standard:    Weather EA
    """

    # The sampling time point is A:1.5-6S，B:25-7
    fs = 250          # sampling rate
    if datasetName == 'A':
        t1 = int(1.5 * fs)  # start time_point
        t2 = int(6 * fs)  # end time_point
    elif datasetName == 'B':
        t1 = int(2.5 * fs)  # start time_point
        t2 = int(7 * fs)  # end time_point
    # A sampling period, sampling time points
    T = t2-t1         # length of the MI trial (samples or time_points)

    # Read data from a data set
    source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label = Load_data_transfer_learing_LOSO(datasetName=datasetName, path=dataPath, targetSub=nTargetSub)
    n_trials, n_channels, _ = source_data.shape

    # Convert source domain data
    # A gets the data from 1.5s to 6s, and reshape
    # B gets the data from 2.5s to 7s, and reshape
    source_data = source_data[:, :, t1:t2].reshape(n_trials, 1, n_channels, T)
    # Converts the category label to binary
    source_label_onehot = (source_label-1).astype(int)
    source_label_onehot = tf.keras.utils.to_categorical (source_label_onehot)

    # Transform the target domain test data
    n_trials, n_channels, _ = target_train_data.shape
    target_train_data = target_train_data[:, :, t1:t2].reshape(n_trials, 1, n_channels, T)
    target_train_label_onehot = (target_train_label-1).astype(int)
    target_trian_label_onehot = tf.keras.utils.to_categorical(target_train_label_onehot)

    # Prepare testing data
    n_trials, n_channels, _ = target_test_data.shape
    target_test_data = target_test_data[:, :, t1:t2].reshape(n_trials, 1, n_channels, T)
    target_test_label_onehot = (target_test_label-1).astype(int)
    target_test_label_onehot = tf.keras.utils.to_categorical(target_test_label_onehot)

    # Transform the data type
    source_data = source_data.astype(np.float32)
    target_train_data = target_train_data.astype(np.float32)
    target_test_data = target_test_data.astype(np.float32)

    # TODO:Standardize the data
    # if (is_standard == True):
    #    X_train, X_test = standardize_data(X_train, X_test, N_ch)

    return source_data, source_label_onehot, target_train_data, target_trian_label_onehot, target_test_data, target_test_label_onehot


def Load_data_transfer_learing_LOSO(datasetName, path, targetSub):

    """
        Read data set
        param
           datasetName:
           path:
           targetSub:      Target subject number
    """
    source_data = []
    source_label = []
    target_train_data = []
    target_train_label = []
    target_test_data = []
    target_test_label = []

    # Obtain subject data one by one
    for sub in range(0, 9):
        # path = data_path+'s' + str(sub+1) + '/'
        XTrain, YTrain = Load_data_form_set(datasetName, path, sub+1, bIstraining=True)
        XTest, YTest = Load_data_form_set(datasetName, path, sub+1, bIstraining=False)

        if sub+1 == targetSub:  # Target subject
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


def Load_data_form_set(datasetName, path, targetSub, bIstraining, all_trials=True):
    """
    Read data set
     param
        datasetName:
        path:
        targetSub:      Target subject number
        bIstraining:    Whether it is training set
        all_trials: bool
            if True, load all trials
            if False, ignore trials with artifacts
    """
    # Define MI-trials parameters
    n_channels, n_tests, window_Length, dataPath = GetParamFromDatasetName(datasetName, path)

    class_return = np.zeros(n_tests)
    data_return = np.zeros((n_tests, n_channels, window_Length))

    NO_valid_trial = 0  # 统计有效trial
    if bIstraining:
        matObj = sio.loadmat(dataPath + str(targetSub) + 'T.mat')
    else:
        matObj = sio.loadmat(dataPath + str(targetSub) + 'E.mat')

    matObj_data = matObj['data']                 # get the "data" field in the object returned by MATLAB.
    for nSession in range(0, matObj_data.size):  # One session per loop
        matObj_data1 = matObj_data[0, nSession]  # Obtain [1, 1], with [[()]]
        matObj_data2 = [matObj_data1[0, 0]]      # Obtain a list of several arrays, with [()]
        matObj_data3 = matObj_data2[0]           # Remove the outermost [], leaving a tuple (), which contains 8 array objects
        X 		     = matObj_data3[0]           # [29683, 25] corresponds to the time points of each channel
        X_trial 	 = matObj_data3[1]           # [., 1] represents the start time of each action
        Y 		     = matObj_data3[2]           # [., 1] represents the label of each action
        a_artifacts  = matObj_data3[5]           # [., 1] represents the artifacts of each action ？？？

        for trial in range(0, X_trial.size):
            if a_artifacts[trial] != 0 and not all_trials:
                continue
            # Read one experiment sample, data_return[experiment number, channel number, time point data]
            data_return[NO_valid_trial, :, :] = np.transpose(X[int(X_trial[trial]):(int(X_trial[trial])+window_Length), :n_channels])
            class_return[NO_valid_trial] = int(Y[trial])
            NO_valid_trial += 1

    return data_return[0:NO_valid_trial, :, :], class_return[0:NO_valid_trial]


def GetParamFromDatasetName(datasetName, dataPath):
    """
    Read data set
    param
    datasetName:
    dataPath:
    """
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
        n_tests = 6*48*2    # don't know how many. Just open enough to fit
        window_Length = 7*fs
    else:
        print('Error: datasetName is not A or B')
        return

    dataPath = dataPath + datasetName + '0'

    return n_channels, n_tests, window_Length, dataPath