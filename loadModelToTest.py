# 此模块用于读取模型并预测
import argparse
import os
import time
import numpy as np
import tensorflow as tf
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, cohen_kappa_score

import utils
from dataset import Load_data_form_set


def dummy_loss(self, y_true, y_pred):
    """
    Return the model's output directly
    """
    return y_pred


def GetTestData(input_params):

    XTest, YTest = Load_data_form_set(datasetName=input_params.dataset, path=input_params.data_path,
                                      targetSub=input_params.n_targetSub, bIstraining=False)

    # The sampling time point is A:1.5-6S，B:25-7
    fs = 250  # sampling rate
    if input_params.dataset == 'A':
        t1 = int(1.5 * fs)  # start time_point
        t2 = int(6 * fs)  # end time_point
    elif input_params.dataset == 'B':
        t1 = int(2.5 * fs)  # start time_point
        t2 = int(7 * fs)  # end time_point
    # A sampling period, sampling time points
    T = t2 - t1  # length of the MI trial (samples or time_points)

    n_trials, n_channels, _ = XTest.shape

    # Convert source domain data
    # A gets the data from 1.5s to 6s, and reshape
    # B gets the data from 2.5s to 7s, and reshape
    source_data = XTest[:, :, t1:t2].reshape(n_trials, 1, n_channels, T)
    # Converts the category label to binary
    source_label_onehot = (YTest - 1).astype(int)
    source_label_onehot = tf.keras.utils.to_categorical(source_label_onehot)

    # Convert the experimental data type
    source_data = source_data.astype(np.float32)

    return source_data, source_label_onehot


if __name__ == '__main__':
    # input data set
    datasetPath = './data/OriginalDataSetB/'  # path for dataset A

    # Get params
    input_params_parser = argparse.ArgumentParser()

    input_params_parser.add_argument('--modelPath', default='./Model_and_Result/cyc=0_ide=10/2B/s4Bmodel/save')
    input_params_parser.add_argument('--dataset', default='B')
    input_params_parser.add_argument('--n_targetSub', default=4, type=int)
    input_params_parser.add_argument('--data_path', default=datasetPath)
    input_params_parser.add_argument('--n_classes', default=2, type=int)

    input_params = input_params_parser.parse_args()

    # The folder where the results are stored
    result_path = './test/' + input_params.dataset + '/' + str(input_params.n_targetSub)

    # Check whether the folder exists. If yes, delete it and then create it again
    if os.path.exists(result_path):
        tf.io.gfile.rmtree(result_path)
    os.makedirs(result_path)

    result_file = result_path + '/redict.log'

    # load data
    XTest, YTest = GetTestData(input_params)
    # load model
    loadedModel = tf.keras.models.load_model(input_params.modelPath, custom_objects={'dummy_loss': dummy_loss})

    test_start_time = time.time()

    # Make a prediction with the test data set of the target domain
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

    # Generate visual feature maps
    # tsne_result = TSNE(n_components=2, learning_rate=100, random_state=501, init='pca').fit_transform(
    #     latent_feat_t)  # 降至2维
    # label_for_visualization = [np.argmax(i) for i in YTest]
    # fig_feature_map = utils.plot_feature_map(tsne_result, label_for_visualization,
    #                                          't-SNE embedding of the EEG deep features of EEG-CycleGAN')
    # # Save the visual feature map
    # fig_feature_map_path = './test/' + str(input_params.n_targetSub) + '/' + input_params.dataset + '/test_feature_visualization.svg'
    # fig_feature_map.savefig(fig_feature_map_path, format='svg', dpi=150)

    utils.save_confusion(YTest, prob_test, result_path+'/confusion_matrix.svg', input_params.n_classes)

    tsne_result = TSNE(n_components=2, learning_rate=100, random_state=501, init='pca').fit_transform(latent_feat_t)  # 降至2维
    label_for_visualization = [np.argmax(i) for i in YTest]
    utils.plot_feature_map(tsne_result, label_for_visualization,
                           't-SNE embedding of the EEG deep features of EEG-CycleGAN',
                           input_params.n_classes, result_path)

    if os.path.exists(result_file):
        append_write = 'a'  # append if already exists
    else:
        append_write = 'w'  # make a new file if not

    with open(result_file, append_write) as text_file:
        text_file.write("Subject %d，\n. "
                        "acc on test set: %.4f, kappa: %.4f\n"
                        % (input_params.n_targetSub, acc, kappa))

    # print result
    print('Test Acc: %.4f,\n Test Kappa: %.4f,\n per epoch predict Time: %.4f,\n Per sample Predict avenge Time: %.4f' % (
        acc, kappa, per_epoch_test_time, every_predict_average_time))
# , custom_objects={"custom_loss": custom_loss}