import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
import tensorflow as tf


def plt_confusion_quick_A():
    # coding=utf-8
    # import matplotlib.pyplot as plt
    # import numpy as np
    # from sklearn.metrics import confusion_matrix

    save_flg = True

    # confusion = confusion_matrix(y_test, y_pred)
    # Set A
    confusion = np.array([[0.84, 0.074, 0.035,  0.044, ],
                          [0.06, 0.83 , 0.06,   0.042, ],
                          [0.05, 0.033, 0.84,   0.064, ],
                          [0.05, 0.063, 0.065,  0.85, ],
                          ])

    plt.figure(figsize=(16, 14))  # 设置图片大小

    # 1.热度图，后面是指定的颜色块，cmap可设置其他的不同颜色
    plt.imshow(confusion, cmap=plt.cm.Greens)
    plt.colorbar()  # 右边的colorbar

    # 2.设置坐标轴显示列表
    indices = range(len(confusion))
    classes = ['Left hand', 'Right hand', 'Feet', 'Tongue']
    # 第一个是迭代对象，表示坐标的显示顺序，第二个参数是坐标轴显示列表
    plt.xticks(indices, classes, rotation=45, fontdict={'family' : 'Times New Roman', 'size':22})  # 设置横坐标方向，rotation=45为45度倾斜
    plt.yticks(indices, classes, fontdict={'family' : 'Times New Roman', 'size':22})

    # 3.设置全局字体
    # 在本例中，坐标轴刻度和图例均用新罗马字体['TimesNewRoman']来表示
    # ['SimSun']宋体；['SimHei']黑体，有很多自己都可以设置
    # plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['font.sans-serif'] = ['TimesNewRoman']
    # plt.rcParams['axes.unicode_minus'] = False

    # 4.设置坐标轴标题、字体
    plt.ylabel('True label', fontdict={'family' : 'Times New Roman', 'size':26})
    plt.xlabel('Predicted label', fontdict={'family' : 'Times New Roman', 'size':26} )
    plt.title('Confusion matrix', fontdict={'family' : 'Times New Roman', 'size':26})

    #plt.xlabel('预测值')
    #plt.ylabel('真实值')
    #plt.title('混淆矩阵', fontsize=12, fontfamily="SimHei")  # 可设置标题大小、字体

    # 5.显示数据
    normalize = True
    fmt = '.2f' if normalize else 'd'
    thresh = confusion.max() / 2.

    for i in range(len(confusion)):  # 第几行
        for j in range(len(confusion[i])):  # 第几列
            plt.text(j, i, format(confusion[i][j], fmt),
                     fontdict={'family': 'Times New Roman', 'size': 26},
                     horizontalalignment="center",  # 水平居中。
                     verticalalignment="center",  # 垂直居中。
                     color="white" if confusion[i, j] > thresh else "black")

    # 6.保存图片
    if save_flg:
        #plt.savefig("./picture/confusion_matrix.png")
        plt.savefig('Model_and_Result/ConfusionMats/confusionmatrix32.svg', format='svg', dpi=500)

    # 7.显示
    plt.show()


def plt_confusion_quick_B(y_true, y_pred, num_classes):
    # coding=utf-8
    # import matplotlib.pyplot as plt
    # import numpy as np
    # from sklearn.metrics import confusion_matrix

    save_flg = True

    confusion = confusion_matrix(y_true, y_pred)

    # Set B
    # confusion = np.array([[0.88, 0.11],
    #                       [0.12, 0.89],
    #                       ])



    plt.figure(figsize=(16, 14))  # 设置图片大小

    # 1.热度图，后面是指定的颜色块，cmap可设置其他的不同颜色
    plt.imshow(confusion, cmap=plt.cm.Greens)
    plt.colorbar()  # 右边的colorbar

    # 2.设置坐标轴显示列表
    indices = range(len(confusion))

    if num_classes == 4:
        classes = ['Left hand', 'Right hand', 'Feet', 'Tongue']
    else:
        classes = ['Left hand', 'Right hand']
    # 第一个是迭代对象，表示坐标的显示顺序，第二个参数是坐标轴显示列表
    plt.xticks(indices, classes, rotation=45, fontdict={'family' : 'Times New Roman', 'size':22})  # 设置横坐标方向，rotation=45为45度倾斜
    plt.yticks(indices, classes, fontdict={'family' : 'Times New Roman', 'size':22})

    # 3.设置全局字体
    # 在本例中，坐标轴刻度和图例均用新罗马字体['TimesNewRoman']来表示
    # ['SimSun']宋体；['SimHei']黑体，有很多自己都可以设置
    # plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['font.sans-serif'] = ['TimesNewRoman']
    # plt.rcParams['axes.unicode_minus'] = False

    # 4.设置坐标轴标题、字体
    plt.ylabel('True label', fontdict={'family' : 'Times New Roman', 'size':26})
    plt.xlabel('Predicted label', fontdict={'family' : 'Times New Roman', 'size':26} )
    plt.title('Confusion matrix', fontdict={'family' : 'Times New Roman', 'size':26})

    #plt.xlabel('预测值')
    #plt.ylabel('真实值')
    #plt.title('混淆矩阵', fontsize=12, fontfamily="SimHei")  # 可设置标题大小、字体

    # 5.显示数据
    normalize = True
    fmt = '.2f' if normalize else 'd'
    thresh = confusion.max() / 2.

    for i in range(len(confusion)):  # 第几行
        for j in range(len(confusion[i])):  # 第几列
            plt.text(j, i, format(confusion[i][j], fmt),
                     fontdict={'family': 'Times New Roman', 'size': 26},
                     horizontalalignment="center",  # 水平居中。
                     verticalalignment="center",  # 垂直居中。
                     color="white" if confusion[i, j] > thresh else "black")

    # 6.保存图片
    if save_flg:
        #plt.savefig("./picture/confusion_matrix.png")
        plt.savefig('Model_and_Result/ConfusionMats/confusionmatrix32.svg', format='svg', dpi=500)

    # 7.显示
    plt.show()

    plt.close()


def save_confusion(y_true, y_pred, savePath, num_classes):

    # 假设y_true和y_pred都包含四个类别的标签，可以是数字形式或one-hot编码形式
    conf_matrix = confusion_matrix(np.argmax(y_true, axis=1), np.argmax(y_pred, axis=1))

    if num_classes == 4:
        strLabel = ['Left Hand', 'Right Hand', 'Feet', 'Tongue']
        conf_matrix = conf_matrix / 72 * 100
    else:
        strLabel = ['Left Hand', 'Right Hand']
        conf_matrix = conf_matrix / 160 * 100
        # dataset 2B's test data num maybe different
        # conf_matrix = conf_matrix / 140 * 100

    # 绘制混淆矩阵的热力图
    # 设置图形大小
    plt.figure(figsize=(8, 6))
    sns.heatmap(data=conf_matrix, annot=True, fmt='.2f', cmap='Blues', xticklabels=strLabel, yticklabels=strLabel)
    plt.xlabel('Predicted labels')
    plt.ylabel('True labels')
    plt.title('Confusion Matrix')
    plt.savefig(savePath, format='svg', dpi=500)



# 画一个有两个折线的图，并保存图片
def Save2LineChart(savePath, x, y1, y2, xLabel, yLabel1, yLabel2, tittle, lineColor1, lineColor2):
    fig = plt.figure()
    # 画出折线图
    plt.plot(x, y1, label=yLabel1, color=lineColor1)
    plt.plot(x, y2, label=yLabel2, color=lineColor2)

    # 添加标签和标题
    plt.xlabel(xLabel)
    plt.title(tittle)

    # 添加图例
    plt.legend()

    # 保存图片
    fig.savefig(savePath)

    # 关闭当前图形的函数
    plt.close()


# 画一个折线的图，并保存图片
def SaveLineChart(savePath, x, y, xLabel, yLabel, tittle, lineColor):
    # 创建图形窗口
    fig = plt.figure()

    # 画出折线图
    plt.plot(x, y, label=yLabel, color=lineColor)

    # 添加标签和标题
    plt.xlabel(xLabel)
    plt.title(tittle)

    # 添加图例
    plt.legend()

    # 保存图片
    fig.savefig(savePath)

    # 关闭当前图形的函数
    plt.close()


def plot_feature_map(data, label, title, num_classes, save_path):
    if num_classes == 4:
        strLabel = ['Left Hand', 'Right Hand', 'Feet', 'Tongue']
    else:
        strLabel = ['Left Hand', 'Right Hand']

    data_min, data_max = np.min(data, 0), np.max(data, 0)
    k = (15-(-15)) / (data_max-data_min)

    data = -15.0 + k * (data-data_min)

    legend = []  # 防止图例重复
    # 创建图形窗口
    plt.figure()
    for i in range(data.shape[0]):
        # label为 0 1 2 3分别对应左手（红色），右手（蓝色），双脚（绿色），舌头（紫色）
        if len(legend) >= num_classes:
            plt.scatter(x=data[i, 0], y=data[i, 1], s=20, color=plt.cm.Set1((label[i] + 1.0) / 10.), marker='o')
        else:
            if label[i] in legend:
                plt.scatter(x=data[i, 0], y=data[i, 1], s=20, color=plt.cm.Set1((label[i] + 1.0) / 10.), marker='o')
            else:
                plt.scatter(x=data[i, 0], y=data[i, 1], s=20, color=plt.cm.Set1((label[i] + 1.0) / 10.), marker='o',
                            label=strLabel[label[i]])
                legend.append(label[i])

    # 添加图例
    plt.legend()

    plt.title(title)

    # 保存可视化特征图
    fig_feature_map_path = save_path + '/feature_visualization.svg'
    plt.savefig(fig_feature_map_path, format='svg', dpi=150)

def get_flops_and_params(loadedModel):
    # ------------------- 使用 keras-flops 计算 GFLOPs -------------------
    def calculate_flops(model):
        # 创建虚拟输入
        if isinstance(model.input, list):
            dummy_inputs = [tf.random.uniform((1,) + inp.shape[1:]) for inp in model.inputs]
        else:
            dummy_inputs = tf.random.uniform((1,) + model.input.shape[1:])

        # 使用tf.function包装forward pass
        @tf.function
        def forward_pass(x):
            return model(x)

        # 获取计算图
        graph = forward_pass.get_concrete_function(dummy_inputs).graph

        # 计算FLOPs
        with tf.compat.v1.Session(graph=graph) as sess:
            flops = tf.compat.v1.profiler.profile(
                graph,
                options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            )
        return flops.total_float_ops

    try:
        flops = calculate_flops(loadedModel)
        gflops = flops / 1e9
        print(f"FLOPS: {flops:,}")
        print(f"GFLOPs: {gflops:.2f}")
    except Exception as e:
        print(f"计算FLOPS时出错: {e}")

    # 参数量
    total_params = loadedModel.count_params()
    print(f"总参数量: {total_params:,}")



def new_plot_feature_map(data, label, title, num_classes, save_path, strLabel):
    # 设置字体为 SimHei 显示中文
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['font.size'] = 16
    matplotlib.rcParams['axes.unicode_minus'] = False  # 正确显示负号
    # if num_classes == 4:
    #     strLabel = ["左手", "右手", "双脚", "舌头"]
    # else:
    #     strLabel = ['左手', '右手']

    data_min, data_max = np.min(data, 0), np.max(data, 0)
    k = (15-(-15)) / (data_max-data_min)

    data = -15.0 + k * (data-data_min)

    legend = []  # 防止图例重复
    all_markers = ['o','^', 's', 'D', 'v', 'p', '*', 'h', 'H', '+', 'x', '|', '_']
    # 创建图形窗口
    plt.figure()
    for i in range(data.shape[0]):
        # label为 0 1 2 3分别对应左手（红色），右手（蓝色），双脚（绿色），舌头（紫色）
        if len(legend) >= num_classes:
            plt.scatter(x=data[i, 0], y=data[i, 1], s=35, color=plt.cm.Set1((label[i] + 1.0) / 10.), marker=all_markers[label[i]])
        else:
            if label[i] in legend:
                plt.scatter(x=data[i, 0], y=data[i, 1], s=35, color=plt.cm.Set1((label[i] + 1.0) / 10.), marker=all_markers[label[i]])
            else:
                plt.scatter(x=data[i, 0], y=data[i, 1], s=35, color=plt.cm.Set1((label[i] + 1.0) / 10.), marker=all_markers[label[i]],
                            label=strLabel[label[i]])
                legend.append(label[i])

    plt.xlabel("feature1")
    plt.ylabel("feature2")
    # 添加图例
    plt.legend(loc='upper left', borderpad=0.1, markerscale=1.25)

    plt.title(title)

    # 保存可视化特征图
    fig_feature_map_path = save_path + '/feature_visualization.svg'
    plt.savefig(fig_feature_map_path, format='svg', dpi=150)


def new_save_confusion(y_true, y_pred, savePath, num_classes, strLabel):

    # 假设y_true和y_pred都包含四个类别的标签，可以是数字形式或one-hot编码形式
    conf_matrix = (confusion_matrix(y_true, y_pred))
    conf_matrix = conf_matrix.astype(float)


    unique_values = np.unique(y_true)
    for i in range(0, len(unique_values)):
        count_i = np.sum(y_true == i)
        conf_matrix[i] = conf_matrix[i] / count_i * 100.00

    # 绘制混淆矩阵的热力图
    # 设置图形大小
    plt.figure(figsize=(8, 6))
    sns.heatmap(data=conf_matrix, annot=True, fmt='.2f', cmap='Blues', xticklabels=strLabel, yticklabels=strLabel)
    plt.xlabel('Predicted labels')
    plt.ylabel('True labels')
    plt.title('Confusion Matrix')
    plt.savefig(savePath, format='svg', dpi=500)

    return conf_matrix

