import argparse
import os
import random
import numpy as np
import tensorflow as tf
import dataset
from models import EEGCycleGANModel
from sklearn.metrics import accuracy_score, cohen_kappa_score
import utils

def Set_GPU():
    # 查看 TensorFlow 是否能找到可用的 GPU 设备
    print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
    # 返回GPU物理设备
    physical_gpus = tf.config.list_physical_devices('GPU')
    if physical_gpus:
        # 设置仅使用第 0 块 GPU
        tf.config.set_visible_devices(physical_gpus[0], 'GPU')

        # 确保 TensorFlow 正确看到设备更改
        assert len(tf.config.list_logical_devices('GPU')) == 1

        tf.config.experimental.set_virtual_device_configuration
        (
            physical_gpus[0],
            [tf.config.experimental.VirtualDeviceConfiguration(1024)]
        )
        logical_gpus = tf.config.list_logical_devices("GPU")
    else:
        print("No GPU devices available")

def Perpare_Parameters():
    # 模型参数
    # 输入数据集
    datasetPath = './data/OriginalDataSetA/'  # path for dataset A

    input_params_parser = argparse.ArgumentParser()

    input_params_parser.add_argument('--dataset', default='A')
    input_params_parser.add_argument('--n_classes', default=4, type=int)   # A:4 B:2
    input_params_parser.add_argument('--n_channels', default=22, type=int) # A:22 B:3
    input_params_parser.add_argument('--is_standard', default=False, type=bool)

    input_params_parser.add_argument('--data_path', default=datasetPath)
    input_params_parser.add_argument('--num_subjects', default=9, type=int)
    input_params_parser.add_argument('--n_targetSub', default=1, type=int)

    input_params_parser.add_argument('--batch_size', default=32, type=int)
    input_params_parser.add_argument('--epochs', default=200, type=int)
    input_params_parser.add_argument('--lr', default=0.0005, type=float)
    input_params_parser.add_argument('--exp_name', default='CYC_GAN')               # 实验名

    # input_params_parser.add_argument('--patience', default=300, type=int)           #change to 20 maybe?
    input_params_parser.add_argument('--n_train', default=1, type=int)              # 一个模型训练多少次
    # input_params_parser.add_argument('--LearnCurves', default=False, type=bool)      # whether to plot learning curve
    input_params_parser.add_argument('--stop_criteria', default='test_acc')         # 停止条件

    input_params_parser.add_argument('--gradient_penalty_weight', default=0.1, type=float)
    input_params_parser.add_argument('--classfication_loss_w', default=1.0, type=float)

    input_params_parser.add_argument('--cycle_loss_weight', default=0.15, type=float)
    input_params_parser.add_argument('--identity_loss_w', default=0.3, type=float)

    input_params = input_params_parser.parse_args()

    return input_params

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
            os.rmdir(result_dir)
        os.makedirs(result_dir)

        # Get training and test data
        # 默认独热编码用于标签，默认数据读入使用float32格式
        source_data, source_label, target_train_data, target_train_label, target_test_data, target_test_label = dataset.get_data_transfer_learning(datasetName=input_params.dataset, dataPath= input_params.data_path, nTargetSub=targertSub, is_standard= input_params.is_standard)

        training_time = 0.0
        testing_time = 0.0
        batch_size = input_params.batch_size

        # Iteration over multiple runs
        # 一个模型重复实验的次数，默认1次
        for eachTrain in range(input_params.n_train):    # n_train determines How many repetitions of training for subject i.

            pltX = []
            pltY_train_acc = []
            pltY_test_acc = []
            pltY_test_loss = []
            pltY_train_loss = []
            pred_train = []       #prediction result of training训练集预测结果
            idx_epoch = []

            # 得到模型
            cycleGANModel = EEGCycleGANModel(input_params)

            # 总的batch数目
            max_iter = int(len(source_data) / batch_size)

            # 开启epochs轮训练
            best_acc = 0.0
            result_file = result_dir + '/training_log.txt'

            for epoch in range(input_params.epochs):

                # 得到源于数据的索引值
                sam_list_s = list(range(len(source_data)))
                # 打乱源域数据的索引
                random.shuffle(sam_list_s)

                # train_start_time = time.time()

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
                    loss_sum, latent_feat_s, latent_feat_t, t2s, s2t, prob_t, prob_s = cycleGANModel.combinedModel.predict([signal_train_s, signal_train_t, label_train_s, label_train_t])

                    # **************************************************************
                    # 鉴别器训练
                    # **************************************************************
                    # train_on_batch:
                    #   单输出模型，既有loss，也有metrics, 此时 y_pred 为一个列表，代表这个 mini-batch 的 loss 和 metrics,列表长度为 1+len(metrics)
                    cycleGANModel.combinedModel.trainable = False
                    cycleGANModel.Discrminators_combined.trainable = True
                    # placeholder label 因为我们要自己处理loss，这里label给个维度符合的就行了。
                    placeholder_label = np.zeros(shape=(batch_size,))
                    d_loss = cycleGANModel.Discrminators_combined.train_on_batch(x=[latent_feat_s, latent_feat_t, t2s, s2t], y=placeholder_label)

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
                        x=[signal_train_s, signal_train_t, label_train_s, label_train_t ],
                        y=[placeholder_label0, placeholder_label1, placeholder_label2, placeholder_label3, placeholder_label4, placeholder_label5, placeholder_label6])
                    
                    # 把对目标域的预测结果存起来
                    pred_train.extend(prob_t)
                    idx_epoch.extend(batch_tar_idx)

                # 累加一下训练时间
                # train_end_time = time.time()
                # per_epoch_train_time = (train_end_time - train_start_time)
                # training_time += per_epoch_train_time

                # 计算一下训练准确率，用的是目标域训练数据
                array_pred_train = np.array(pred_train)
                accTrain = accuracy_score(np.argmax(target_train_label[idx_epoch], 1), np.argmax(array_pred_train, 1))

                # 取到目标域测试数据
                label_test = target_test_label
                signal_test = target_test_data
                if len(signal_test.shape) != 4:
                    signal_test = np.expand_dims(signal_test, axis=-1)

                signal_placeholder = signal_test   # only used for placeholding purposes

                # test_start_time = time.time()

                # 用目标域的测试数据集做一次预测
                loss_sum, latent_feat_s, latent_feat_t, t2s, s2t, prob_test, prob_s = cycleGANModel.combinedModel.predict([signal_test, signal_test, label_test, label_test])

                # test_end_time = time.time()
                # per_epoch_test_time = test_end_time - test_start_time
                # testing_time += per_epoch_test_time

                # GET ACC
                acc = accuracy_score(np.argmax(label_test, 1), np.argmax(prob_test, 1))
                kappa = cohen_kappa_score(np.argmax(label_test, 1), np.argmax(prob_test, 1))

                # 绘制折线图
                pltX.append(epoch + 1)
                pltY_train_acc.append(accTrain)
                pltY_test_acc.append(acc)
                pltY_test_loss.append(np.mean(loss_sum))
                utils.Save2LineChart(savePath=result_dir + '/acc_line.png', x=pltX, y1=pltY_train_acc , y2=pltY_test_acc,
                                     xLabel='epoch', yLabel1='train_acc', yLabel2='test_acc',
                                     lineColor1='blue', lineColor2='green',
                                     tittle=targertSub)
                utils.SaveLineChart(savePath=result_dir + '/loss_line.png', x=pltX, y=pltY_test_loss, xLabel='epoch',
                                    yLabel='loss_sum',
                                    tittle=targertSub, lineColor='red')

                print('[Epoch: %2d / %2d]\n' % (epoch+1, input_params.epochs))
                print('[Accuracy: %f ]\n' % acc)

                if(acc > best_acc):
                    best_acc = acc
                    best_kappa = kappa


                if os.path.exists(result_file):
                    append_write = 'a'  # append if already exists
                else:
                    append_write = 'w'  # make a new file if not

                with open(result_file, append_write) as text_file:
                    text_file.write("[EPOCH: %2d / %2d ]  acc on train set: %.4f, acc on test set: %.4f, kappa: %.4f\n"
                                    % (epoch + 1, input_params.epochs,  accTrain, acc, kappa))
            
            with open(result_file, 'a') as text_file:
                text_file.write("Best Acc for subject %d is: %f (%f)\n" % (targertSub, best_acc, best_kappa))
            
            



            




if __name__ == '__main__':

    print('Start Training...')

    Set_GPU()

    input_params = Perpare_Parameters()

    # Train the model
    Train(input_params)

    print('Target subject %d Done!' % input_params.n_targetSub)

    
