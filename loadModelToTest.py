# 此模块用于读取模型并预测
import argparse
import os
import tempfile
import time
import numpy as np
import tensorflow as tf
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

import utils
import dataset
# from keras_flops import get_flops




def dummy_loss(self, y_true, y_pred):
    '''
    Return the model's output directly
    '''
    return y_pred


def Get_BCIIV_TestData(input_params):

    XTest, YTest = dataset.Load_data_form_set(datasetName=input_params.dataset, path=input_params.data_path,
                                      targetSub=input_params.n_targetSub, bIstraining=False)

    # 采样时间点为A:1.5-6S，B:25-7
    fs = 250  # sampling rate
    if input_params.dataset == 'A':
        t1 = int(1.5 * fs)  # start time_point
        t2 = int(6 * fs)  # end time_point
    elif input_params.dataset == 'B':
        t1 = int(2.5 * fs)  # start time_point
        t2 = int(7 * fs)  # end time_point
    # 一个采样周期，的采样时间点数
    T = t2 - t1  # length of the MI trial (samples or time_points)

    n_trials, n_channels, _ = XTest.shape

    # 转换源域数据
    # A拿到1.5s到6s的数据，并且进行reshape
    # B拿到2.5s到7s的数据，并且进行reshape
    source_data = XTest[:, :, t1:t2].reshape(n_trials, 1, n_channels, T)
    # 将类别标签转化为二进制
    source_label_onehot = (YTest - 1).astype(int)
    source_label_onehot = tf.keras.utils.to_categorical(source_label_onehot)

    # 转换一下实验数据类型
    source_data = source_data.astype(np.float32)

    return source_data, source_label_onehot

def Get_HighGamma_data(datasetName, dataPath, nTargetSub, is_standard):
    """
    :param datasetName: 数据集名称A/B
    :param dataPath:    数据集路径
    :param nTargetSub:  目标域受试者编号
    :param is_standard: 是否进行标准化
    :return: np_data, label,
    """
    T = 1125

    # 从数据集中读取数据
    XTest, YTest = dataset.Load_HighGamma_data_form_set(datasetName, dataPath, nTargetSub, bIsTraining=False)

    # Prepare testing data
    n_trials, n_channels, _ = XTest.shape
    XTest = XTest[:, :, :].reshape(n_trials, 1, n_channels, T)
    YTest = dataset.tf.keras.utils.to_categorical(YTest)

    # 转换一下实验数据类型
    XTest = XTest.astype(np.float32)


    # TODO:在这里加EA处理
    # Prepare training data
    # EA处理
    # TODO:在这里加EA处理
    # Standardize the data
    # if (is_standard == True):
    #    X_train, X_test = standardize_data(X_train, X_test, N_ch)

    return XTest, YTest

def Get_OpenBMI_data(datasetName, dataPath, nTargetSub, is_standard):
    """
    :param datasetName: 数据集名称A/B
    :param dataPath:    数据集路径
    :param nTargetSub:  目标域受试者编号
    :param is_standard: 是否进行标准化
    :return: np_data, label,
    """
    T = 250

    # 从数据集中读取数据
    XTest, YTest = dataset.Load_OpenBMI_data_test_set(datasetName, dataPath, nTargetSub, bIsTraining=False)

    # Prepare testing data
    n_trials, n_channels, _ = XTest.shape
    XTest = XTest[:, :, :].reshape(n_trials, 1, n_channels, T)
    YTest = dataset.tf.keras.utils.to_categorical(YTest)

    # 转换一下实验数据类型
    XTest = XTest.astype(np.float32)


    # TODO:在这里加EA处理
    # Prepare training data
    # EA处理
    # TODO:在这里加EA处理
    # Standardize the data
    # if (is_standard == True):
    #    X_train, X_test = standardize_data(X_train, X_test, N_ch)

    return XTest, YTest

def Get_MI5_1_data(datasetName, dataPath, nTargetSub, is_standard):
    """
    :param datasetName: 数据集名称A/B
    :param dataPath:    数据集路径
    :param nTargetSub:  目标域受试者编号
    :param is_standard: 是否进行标准化
    :return: np_data, label,
    """
    T = 300

    # 从数据集中读取数据
    XTest, YTest = dataset.Load_MI5_1_data_test_set(datasetName, dataPath, nTargetSub, bIsTraining=False)

    # Prepare testing data
    n_trials, n_channels, _ = XTest.shape
    XTest = XTest[:, :, :].reshape(n_trials, 1, n_channels, T)
    YTest = (YTest - 1).astype(int)
    YTest = dataset.tf.keras.utils.to_categorical(YTest)

    # 转换一下实验数据类型
    XTest = XTest.astype(np.float32)


    # TODO:在这里加EA处理
    # Prepare training data
    # EA处理
    # TODO:在这里加EA处理
    # Standardize the data
    # if (is_standard == True):
    #    X_train, X_test = standardize_data(X_train, X_test, N_ch)

    return XTest, YTest

if __name__ == '__main__':
    # 输入数据集
    # datasetPath = './data/OriginalDataSetA/'  # path for dataset A
    # datasetPath = './data/HighGamma/'
    # datasetPath = './data/OpenBMI/'
    datasetPath = './data/MI5-1/'

    # 读取参数
    input_params_parser = argparse.ArgumentParser()

    input_params_parser.add_argument('--modelPath', default='./Model_and_Result/history/MI5-1')
    input_params_parser.add_argument('--dataset', default='MI5-1')
    input_params_parser.add_argument('--n_targetSub', default=1, type=int)
    input_params_parser.add_argument('--data_path', default=datasetPath)
    input_params_parser.add_argument('--n_classes', default=2, type=int)
    input_params_parser.add_argument('--strLabel', default=['class1', 'class2'])  # A:["左手", "右手", "双脚", "舌头"]
                                                                                                                    # B:["左手", "右手"]
                                                                                                                    # HighGamma:["左手", "右手", "双脚", "静息"]
                                                                                                                    # OpenBMI:["左手", "右手"]
                                                                                                                    # MI5-1:["左手", "右手"]
                                                                                                                    # ['class1', 'class2', 'class3', 'class4']

    input_params = input_params_parser.parse_args()

    # 存放结果的文件夹
    result_path = './test/' + input_params.dataset + '/' + str(input_params.n_targetSub)

    # 判断文件夹是否存在，如果存在，则先删除再重新创建
    if os.path.exists(result_path):
        tf.io.gfile.rmtree(result_path)
    os.makedirs(result_path)

    result_file = result_path + '/redict.log'

    # 加载数据
    if input_params.dataset == 'HighGamma':
        XTest, YTest = Get_HighGamma_data(input_params.dataset, input_params.data_path, input_params.n_targetSub, False)
    elif input_params.dataset == 'OpenBMI':
        XTest, YTest = Get_OpenBMI_data(input_params.dataset, input_params.data_path, input_params.n_targetSub, False)
    elif input_params.dataset == 'MI5-1':
        XTest, YTest = Get_MI5_1_data(input_params.dataset, input_params.data_path, input_params.n_targetSub, False)
    else:
        XTest, YTest = Get_BCIIV_TestData(input_params)
    # 加载保存的模型
    # load_model_path = f'{input_params.modelPath}/s{input_params.n_targetSub}{input_params.dataset}model/save'
    load_model_path = f'{input_params.modelPath}/s{input_params.n_targetSub}{input_params.dataset}/model/save'
    loadedModel = tf.keras.models.load_model(load_model_path, custom_objects={'dummy_loss': dummy_loss})

    utils.get_flops_and_params(loadedModel)

    # 开始模型预测
    test_start_time = time.time()

    # 用目标域的测试数据集做一次预测
    loss_sum, latent_feat_s, latent_feat_t, t2s, s2t, prob_test, prob_s = loadedModel.predict(
        [XTest, XTest, YTest, YTest])   # If this line of code does not work, then run the following line.
    # loss_sum, latent_feat_s, latent_feat_t, t2s, s2t, prob_test, prob_s, _, _, _, _, _, _, _ = loadedModel.predict(
    #     [XTest, XTest, YTest, YTest])

    test_end_time = time.time()
    per_epoch_test_time = test_end_time - test_start_time
    every_predict_average_time = per_epoch_test_time / len(YTest)

    # GET ACC
    acc = accuracy_score(np.argmax(YTest, 1), np.argmax(prob_test, 1))
    kappa = cohen_kappa_score(np.argmax(YTest, 1), np.argmax(prob_test, 1))

    # 获取真实标签和预测标签
    y_true = np.argmax(YTest, 1)  # 真实标签（one-hot转数字）
    y_pred = np.argmax(prob_test, 1)  # 预测标签（one-hot转数字）

    # ========== 新增：计算F1 Score和其他指标 ==========
    # 计算宏平均F1 Score（考虑所有类别平等）
    f1_macro = f1_score(y_true, y_pred, average='macro')

    print(f"宏平均F1 Score: {f1_macro:.4f}")

    # 生成可视化特征图
    # tsne_result = TSNE(n_components=2, learning_rate=100, random_state=501, init='pca').fit_transform(
    #     latent_feat_t)  # 降至2维
    # label_for_visualization = [np.argmax(i) for i in YTest]
    # utils.plot_feature_map(tsne_result, label_for_visualization,
    #                                          't-SNE embedding of the EEG deep features of EEG-CycleGAN', input_params.n_classes, result_path)
    # 保存可视化特征图
    # fig_feature_map.savefig(fig_feature_map_path, format='svg', dpi=150)



    tsne_result = TSNE(n_components=2, learning_rate=100, random_state=501, init='pca').fit_transform(latent_feat_t)  # 降至2维
    label_for_visualization = [np.argmax(i) for i in YTest]
    utils.new_plot_feature_map(
        data=tsne_result,
        label=label_for_visualization,
        title='',
        num_classes=input_params.n_classes,
        save_path=result_path,
        strLabel=input_params.strLabel)

    utils.new_save_confusion(y_true, y_pred, result_path + '/confusion_matrix.svg', input_params.n_classes,
                             input_params.strLabel)

    if os.path.exists(result_file):
        append_write = 'a'  # append if already exists
    else:
        append_write = 'w'  # make a new file if not

    with open(result_file, append_write) as text_file:
        text_file.write("Subject %d，\n. "
                        "acc on test set: %.4f, kappa: %.4f, 宏平均F1 Score: %.4f\n"
                        % (input_params.n_targetSub, acc, kappa, f1_macro))

    # 打印结果
    print('Test Acc: %.4f,\n Test Kappa: %.4f,\n per epoch predict Time: %.4f,\n Per sample Predict avenge Time: %.4f' % (
        acc, kappa, per_epoch_test_time, every_predict_average_time))
# , custom_objects={"custom_loss": custom_loss}