import argparse
import datetime
import os
import random
import numpy as np
import tensorflow as tf
from sklearn.manifold import TSNE

import dataset
from models import EEGCycleGANModel
from sklearn.metrics import accuracy_score, cohen_kappa_score
import utils
from tensorflow.keras.utils import plot_model
import pydot
import graphviz


def Set_GPU():
    # 返回GPU物理设备
    physical_gpus = tf.config.list_physical_devices('GPU')
    if physical_gpus:
        print("Num GPUs Available: ", len(physical_gpus))
        tf.config.experimental.set_memory_growth(physical_gpus[0], True)
    #     tf.config.experimental.set_virtual_device_configuration(
    #         physical_gpus[0],
    #         [tf.config.experimental.VirtualDeviceConfiguration(1024*1.5)]
    # )
    #     logical_gpus = tf.config.list_logical_devices("GPU")
        return physical_gpus[0]
    else:
        print("No GPU devices available")
        return None


def Perpare_Parameters():
    # 模型参数
    # 输入数据集
    # datasetPath = './data/OriginalDataSetA/'  # path for dataset A
    # data_path = './data/OriginalDataSetB/'   #path for dataset B
    # datasetPath = './data/HighGamma/'  # 14位受试者
    datasetPath = './data/OpenBMI/'  # 54位受试者
    # datasetPath = './data/MI5-1/'  # 5位受试者

    input_params_parser = argparse.ArgumentParser()

    input_params_parser.add_argument('--dataset', default='OpenBMI')
    input_params_parser.add_argument('--n_classes', default=2, type=int)   # A:4  B:2 HighGamma:4  OpenBMI:2  MI5-1:2
    input_params_parser.add_argument('--n_channels', default=62, type=int)   # A:22 B:3 HighGamma:44 OpenBMI:62 MI5-1:118
    input_params_parser.add_argument('--Samples', default=250, type=int)  # 采样时间点数 A/B/HighGamma:1125 OpenBMI:250 MI5-1:300

    input_params_parser.add_argument('--data_path', default=datasetPath)
    input_params_parser.add_argument('--num_subjects', default=54, type=int) # A/B:9 HighGamma:14 OpenBMI:54 MI5-1：5
    input_params_parser.add_argument('--n_targetSub', default=1, type=int)

    input_params_parser.add_argument('--batch_size', default=64, type=int)
    input_params_parser.add_argument('--epochs', default=400, type=int)
    input_params_parser.add_argument('--lr', default=0.0008, type=float)
    input_params_parser.add_argument('--exp_name', default='CYC_GAN')               # 实验名

    # input_params_parser.add_argument('--patience', default=300, type=int)           #change to 20 maybe?
    input_params_parser.add_argument('--n_train', default=1, type=int)              # 一个模型训练多少次
    # input_params_parser.add_argument('--LearnCurves', default=False, type=bool)      # whether to plot learning curve
    input_params_parser.add_argument('--stop_criteria', default='test_acc')         # 停止条件
    input_params_parser.add_argument('--draw_picture', default=False, type=bool)     # 是否绘画各损失和准确率图

    input_params_parser.add_argument('--gradient_penalty_weight', default=0, type=float)
    input_params_parser.add_argument('--classification_loss_w', default=1, type=float)

    input_params_parser.add_argument('--cycle_loss_weight', default=15, type=float) # 15
    input_params_parser.add_argument('--identity_loss_w', default=30, type=float)   # 30
    input_params_parser.add_argument('--discriminate_loss_w', default=1, type=float)
    input_params_parser.add_argument('--generation_loss_w', default=1, type=float)

    input_params = input_params_parser.parse_args()

    return input_params


# with SummaryWriter(log_dir=r"D:\CSDN_point\12_22\logs", comment="Net") as w:
#     w.add_graph(model, input_data)


def Train(input_params):
    n_TargertSub = input_params.n_targetSub
    
    for targertSub in [n_TargertSub]:
        print('\nTraining on subject ', targertSub)

        # 结果为：model = "s5"    s表示subject,受试者，5表示第五个
        model = 's' + str(targertSub)
        # 存放结果的文件夹
        result_dir = './Model_and_Result' + '/' + input_params.exp_name + '/' + model + input_params.dataset

        # 判断文件夹是否存在，如果存在，则先删除再重新创建
        if os.path.exists(result_dir):
            tf.io.gfile.rmtree(result_dir)
        os.makedirs(result_dir)

        # Get training and test data
        # 默认独热编码用于标签，默认数据读入使用float32格式
        if input_params.dataset == 'A' or input_params.dataset == 'B':
            source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label = dataset.get_BCIIV_data_transfer_learning(datasetName=input_params.dataset, dataPath= input_params.data_path, nTargetSub=targertSub)
        elif input_params.dataset == 'HighGamma':
            source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label = dataset.get_HighGamma_data_transfer_learning(
                datasetName=input_params.dataset, dataPath=input_params.data_path, nTargetSub=targertSub)
        elif input_params.dataset == 'OpenBMI':
            source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label = dataset.get_OpenBMI_data_transfer_learning(
                datasetName=input_params.dataset, dataPath=input_params.data_path, nTargetSub=targertSub)
        elif input_params.dataset == 'MI5-1':
            source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label = dataset.get_MI5_1_data_transfer_learning(
                datasetName=input_params.dataset, dataPath=input_params.data_path, nTargetSub=targertSub)
        else:
            print(f'------------error!!!: unknown dataset{input_params.dataset}\n')

        training_time = 0.0
        testing_time = 0.0
        batch_size = input_params.batch_size

        # Iteration over multiple runs
        # 一个模型重复实验的次数，默认1次
        for eachTrain in range(input_params.n_train):    # n_train determines How many repetitions of training for subject i.

            pltX = []
            # 训练准确率
            pred_train = []  # prediction result of training训练集预测结果
            pltY_train_acc = []
            # 测试准确率
            pltY_test_acc = []
            pltY_test_max_acc = []
            # 测试损失
            pltY_test_loss = []
            pltY_test_min_loss = []
            # 训练损失
            train_epoch_loss = []
            pltY_train_min_loss = []
            # 域鉴别器损失
            dis2t_epoch_loss = []
            pltY_dis2t_min_loss = []
            dis2s_epoch_loss = []
            pltY_dis2s_min_loss = []
            # 生成器损失
            s2t_g_loss_epoch_loss = []
            pltY_s2t_g_loss_min_loss = []
            t2s_g_loss_epoch_loss = []
            pltY_t2s_g_loss_min_loss = []
            # 分类器损失
            classification_epoch_loss = []
            pltY_classification_min_loss = []
            # 循环损失
            s2t2s_cycle_epoch_loss = []
            pltY_s2t2s_cycle_min_loss = []
            t2s2t_cycle_epoch_loss = []
            pltY_t2s2t_cycle_min_loss = []
            # 一致性损失
            s2s_id_epoch_loss = []
            pltY_s2s_id_min_loss = []
            t2t_id_epoch_loss = []
            pltY_t2t_id_min_loss = []

            idx_epoch = []
            best_kappa = 0.0
            # 得到模型
            cycleGANModel = EEGCycleGANModel(input_params)

            current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            train_log_dir = 'logs/gradient_tape/' + current_time + '/train'
            test_log_dir = 'logs/gradient_tape/' + current_time + '/test'
            if input_params.n_targetSub == 1:
                train_summary_writer = tf.summary.create_file_writer(train_log_dir)
                test_summary_writer = tf.summary.create_file_writer(test_log_dir)

            max_iter = int(len(source_data) / batch_size)

            # 开启epochs轮训练
            best_acc = 0.0
            result_file = result_dir + '/training_log.txt'

            for epoch in range(input_params.epochs):

                # 得到源于数据的索引值
                sam_list_s = list(range(len(source_data)))
                # 打乱源域数据的索引
                random.shuffle(sam_list_s)

                # 逐个batch进行试验，batch=32
                for itr in range(max_iter):

                    # 从源域中抽取这次训练的数据索引
                    batch_sour_idx = sam_list_s[batch_size*itr:batch_size*(itr+1)]
                    signal_train_s = source_data[batch_sour_idx]

                    # 从目标域随机取出一个batch=32个训练样本
                    batch_tar_idx = np.random.choice(target_train_data.shape[0], len(batch_sour_idx))
                    signal_train_t = target_train_data[batch_tar_idx]

                    # 标签提取
                    label_train_s = source_label[batch_sour_idx]
                    label_train_t = target_train_label[batch_tar_idx]

                    # **************************************************************
                    # 生成器前向传播，得到潜在空间中提取到的特征
                    # **************************************************************
                    _, \
                        latent_feat_s, latent_feat_t, t2s, s2t, \
                        _, _ = cycleGANModel.combinedModel.predict([signal_train_s, signal_train_t, label_train_s, label_train_t])

                    # **************************************************************
                    # 鉴别器训练
                    # **************************************************************
                    # train_on_batch:
                    #   单输出模型，既有loss，也有metrics, 此时 y_pred 为一个列表，代表这个 mini-batch 的 loss 和 metrics,列表长度为 1+len(metrics)
                    cycleGANModel.combinedModel.trainable = False
                    cycleGANModel.Discrminators_combined.trainable = True
                    # placeholder label 因为我们要自己处理loss，这里label给个维度符合的就行了。
                    d_placeholder_label0 = np.zeros(shape=(batch_size, ))
                    d_placeholder_label1 = np.zeros(shape=(batch_size, ))
                    d_placeholder_label2 = np.zeros(shape=(batch_size,))
                    D_loss = cycleGANModel.Discrminators_combined.train_on_batch(x=[latent_feat_s, latent_feat_t, t2s, s2t],
                                                                                                          y=[d_placeholder_label0, d_placeholder_label1, d_placeholder_label2])
                    # 取一下训练损失
                    d_loss = cycleGANModel.Discrminators_combined.predict([latent_feat_s, latent_feat_t, t2s, s2t])

                    # ------------------------------------------------------------------
                    # 生成器训练
                    # Train the Generator
                    # ------------------------------------------------------------------
                    cycleGANModel.combinedModel.trainable = True
                    cycleGANModel.Discrminators_combined.trainable = False
                    # placeholder label 因为我们要自己处理loss，这里label给个维度符合的就行了。
                    placeholder_label0 = np.zeros(shape=(batch_size, ))
                    placeholder_label1 = np.zeros(shape=(batch_size, 64))
                    placeholder_label2 = np.zeros(shape=(batch_size, 64))
                    placeholder_label3 = np.zeros(shape=(batch_size, 64))
                    placeholder_label4 = np.zeros(shape=(batch_size, 64))
                    placeholder_label5 = np.zeros(shape=(batch_size, 4))
                    placeholder_label6 = np.zeros(shape=(batch_size, 4))

                    g_loss = cycleGANModel.combinedModel.train_on_batch(
                        x=[signal_train_s, signal_train_t, label_train_s, label_train_t],
                        y=[placeholder_label0, placeholder_label1, placeholder_label2, placeholder_label3,
                           placeholder_label4, placeholder_label5, placeholder_label6])

                    # 取一下训练损失
                    loss_sum, \
                        _, _, _, _, prob_t, _ = cycleGANModel.combinedModel.predict(
                        [signal_train_s, signal_train_t, label_train_s, label_train_t])

                    # 把对目标域的预测结果存起来
                    pred_train.extend(prob_t)
                    idx_epoch.extend(batch_tar_idx)


                # 计算一下训练准确率，用的是目标域训练数据
                array_pred_train = np.array(pred_train)
                accTrain = accuracy_score(np.argmax(target_train_label[idx_epoch], 1), np.argmax(array_pred_train, 1))

                # 取到目标域测试数据
                label_test = target_test_label
                signal_test = target_test_data
                if len(signal_test.shape) != 4:
                    signal_test = np.expand_dims(signal_test, axis=-1)

                # 用目标域的测试数据集做一次预测
                loss_sum, latent_feat_s, latent_feat_t, t2s, s2t, prob_test, prob_s = cycleGANModel.combinedModel.predict([signal_test, signal_test, label_test, label_test])

                # GET ACC
                acc = accuracy_score(np.argmax(label_test, 1), np.argmax(prob_test, 1))
                kappa = cohen_kappa_score(np.argmax(label_test, 1), np.argmax(prob_test, 1))

                # 绘制折线图
                # if (input_params.draw_picture and epoch % 10 == 0 and epoch != 0):
                #     pltX.append(epoch + 10)
                #     # 准确率
                #     pltY_train_acc.append(accTrain)
                #     pltY_test_max_acc.append(max(pltY_test_acc[epoch - 10:]))
                #     # 总损失
                #     pltY_test_min_loss.append(min(pltY_test_loss[epoch - 10:]))
                #     pltY_train_min_loss.append(min(train_epoch_loss[epoch - 10:]))
                #
                #     # 准确率
                #     utils.Save2LineChart(savePath=result_dir + '/acc_line.svg', x=pltX,
                #                          y1=pltY_train_acc, y2=pltY_test_max_acc,
                #                          xLabel='epoch', yLabel1='train_acc', yLabel2='test_acc',
                #                          lineColor1='blue', lineColor2='green', tittle=str(n_TargertSub) + '-acc')
                #     utils.SaveLineChart(savePath=result_dir + '/loss_line.svg', x=pltX, y=pltY_test_min_loss,
                #                         xLabel='epoch', yLabel='loss_sum', tittle=n_TargertSub, lineColor='red')
                #     # 总损失
                #     utils.Save2LineChart(savePath=result_dir + '/loss_line.svg', x=pltX,
                #                          y1=pltY_train_min_loss, y2=pltY_test_min_loss,
                #                          xLabel='epoch', yLabel1='train_loss', yLabel2='test_loss',
                #                          lineColor1='blue', lineColor2='green', tittle=str(n_TargertSub) + '-loss')
                #
                # elif (input_params.draw_picture and epoch == 0):
                #     pltX.append(1)
                #     pltY_train_acc.append(accTrain)
                #     pltY_test_max_acc.append(max(pltY_test_acc[:]))
                #     pltY_test_min_loss.append(min(pltY_test_loss[:]))
                #     pltY_train_min_loss.append(min(train_epoch_loss[:]))
                #     准确率
                #     utils.Save2LineChart(savePath=result_dir + '/acc_line.svg', x=pltX,
                #                          y1=pltY_train_acc, y2=pltY_test_max_acc,
                #                          xLabel='epoch', yLabel1='train_acc', yLabel2='test_acc',
                #                          lineColor1='blue', lineColor2='green', tittle=str(n_TargertSub) + '-acc')
                #     utils.SaveLineChart(savePath=result_dir + '/loss_line.svg', x=pltX, y=pltY_test_min_loss,
                #                         xLabel='epoch', yLabel='loss_sum', tittle=n_TargertSub, lineColor='red')

                print('[Epoch: %2d / %2d]\n' % (epoch+1, input_params.epochs))
                print('[Accuracy:', acc, ' test loss: ', np.mean(loss_sum), ' ]\n')

                if(acc > best_acc):
                    best_acc = acc
                    best_kappa = kappa

                    # 保存模型
                    cycleGANModel.combinedModel.save_weights(result_dir + '/model/weights')
                    cycleGANModel.combinedModel.save(result_dir + '/model/save')
                    tf.saved_model.save(cycleGANModel.combinedModel, result_dir + '/model/saved_model')

                    # 生成可视化特征图
                    if (input_params.draw_picture):
                        tsne_result = TSNE(n_components=2, learning_rate=100, random_state=501, init='pca').fit_transform(
                            latent_feat_t)  # 降至2维
                        label_for_visualization = [np.argmax(i) for i in label_test]
                        fig_feature_map = utils.plot_feature_map(tsne_result, label_for_visualization,
                                                                 't-SNE embedding of the EEG deep features of EEG-CycleGAN',
                                                                 input_params.n_classes, result_dir)

                if os.path.exists(result_file):
                    append_write = 'a'  # append if already exists
                else:
                    append_write = 'w'  # make a new file if not

                # loss_print = classification_epoch_loss[epoch]
                with open(result_file, append_write) as text_file:
                    text_file.write("[EPOCH: %2d / %2d ]  acc on train set: %.4f, acc on test set: %.4f, kappa: %.4f\n"
                                    % (epoch + 1, input_params.epochs,  accTrain, acc, kappa))
            
            with open(result_file, 'a') as text_file:
                text_file.write("Best Acc for subject %d is: %f (%f)\n" % (targertSub, best_acc, best_kappa))
            
            



            




if __name__ == '__main__':

    print('Start Training...')

    tf.config.run_functions_eagerly(True)

    device = Set_GPU()
    # 设置TensorFlow仅使用第一个GPU
    # tf.config.experimental.set_visible_devices(device, 'GPU')

    input_params = Perpare_Parameters()

    # for targetSub in range(1, input_params.num_subjects+1):
    # for targetSub in range(0, input_params.num_subjects):
    if True:
        # input_params.n_targetSub = targetSub
        print(f'Target subject {input_params.n_targetSub} Begin!')

        # Train the model
        Train(input_params)

        print('Target subject %d Done!' % input_params.n_targetSub)

    
