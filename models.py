
import functools
import tensorflow as tf
from tensorflow.keras.layers import Dense, LeakyReLU, UpSampling1D, Conv2D, BatchNormalization, DepthwiseConv2D
from tensorflow.keras.layers import Input, Reshape, Flatten, Permute, Lambda, Add
from tensorflow.keras.layers import Activation, Dropout, Conv1D, AveragePooling2D, SeparableConv2D
from tensorflow.keras.constraints import max_norm
from tensorflow.keras.models import Model
from tensorflow.keras.losses import categorical_crossentropy, CategoricalCrossentropy
import tf2gan


class EEGCycleGANModel:
    def __init__(self, input_params):
        # 更新学习率 Update learning rate
        self.lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(initial_learning_rate=input_params.lr,
                                                                          decay_steps=10,
                                                                          decay_rate=0.99999,
                                                                          staircase=True)

        # 定义两个优化器 Define two optimizers
        self.generator_opti = tf.keras.optimizers.Adam(learning_rate=self.lr_schedule, beta_1=0.5)
        self.discriminator_opti = tf.keras.optimizers.Adam(learning_rate=self.lr_schedule, beta_1=0.5)

        # 特征提取器 Feature extractor
        self.feat_extractor = self.FeatureExtractor(modelName='FeatureExtractor', datasetName=input_params.dataset,
                                                    Channels=input_params.n_channels)
        
        # 分类器 classifier
        self.classifier = self.Classifier(n_classes=input_params.n_classes, modelName='Classifier')

        # 生成器,一个生成源域特征，一个生成目标域特征 Generator, one for generating source domain features, one for generating target domain features
        self.G_s = self.Generator('GeneratorSource')
        self.G_t = self.Generator('GeneratorTarget')

        # 定义两个域鉴别器 Define two domain discriminators
        self.D_s = self.Discriminitor('DiscriminatorSource')
        self.D_t = self.Discriminitor('DiscriminatorTarget')

        # 定义总的域鉴别器模型 Define the overall domain discriminator model
        self.Discrminators_combined = self.SourceAndTargetDiscriminators(D_s=self.D_s, D_t=self.D_t,
                                                                         gradient_penalty_weight=input_params.gradient_penalty_weight,
                                                                         discriminate_loss_w=input_params.discriminate_loss_w)
        self.Discrminators_combined.compile(loss=self.dummy_loss, optimizer=self.discriminator_opti)

        # 生成器 + 参数固定（暂时不可训练）的鉴别器 Generator + Discriminator with fixed parameters (not trainable for the time being)
        self.combinedModel = self.CombinedModel(Gs2t=self.G_s, Gt2s=self.G_t, D_s=self.D_s, D_t=self.D_t,
                                                feature_extractor=self.feat_extractor,
                                                classifier=self.classifier,
                                                cycle_loss_w=input_params.cycle_loss_weight,
                                                identity_loss_w=input_params.identity_loss_w,
                                                classification_loss_w=input_params.classification_loss_w,
                                                generation_loss_w=input_params.generation_loss_w,
                                                in_chans=input_params.n_channels,
                                                n_classes=input_params.n_classes)
        # 配置组合模型 Configuration combination model
        self.combinedModel.compile(
            loss=[self.dummy_loss, None, None, None, None, None, None],
            optimizer=self.generator_opti)

    def SourceAndTargetDiscriminators(self, D_s, D_t, gradient_penalty_weight, discriminate_loss_w):
        """
        创建源域和目标域的组合辨别器模型。
        Create a combined discriminator model for the source domain and the target domain.
    
        参数:
        - D_s: 源域的鉴别器模型。Discriminator model of the source domain.
        - D_t: 目标域的鉴别器模型。Discriminator model of the target domain.
        - gradient_penalty_weight: 梯度惩罚的权重。Weight of gradient penalty.

        返回:
        - 模型: 包含创建源域和目标域的组合辨别器损失的模型。
        - Model: A model that includes a combined discriminator loss for creating the source domain and the target domain.
        """
        
        # 定义输入的特征向量 Define the input feature vector
        latent_fea_s = Input(shape=(64, ))   # TensorShape([样本数量, 64]) TensorShape([number_of_samples, 64])
        latent_fea_t = Input(shape=(64, ))
        t2s = Input(shape=(64, ))   # TensorShape([样本数量, 64]) TensorShape([number_of_samples, 64])
        s2t = Input(shape=(64, ))

        """
        在这个公式中，前一部分是指真实数据的损失，而后一部分是指生成数据的损失。在生成对抗网络（GAN）的训练中，
        目标是让生成的数据在外观上与真实数据尽可能相似。因此，对于真实数据的损失部分，我们希望它尽可能高，
        表示判别器能够正确地辨别真实数据[1]. 反之，对于生成的数据的损失部分，我们希望它尽可能低，
        表示判别器难以区分生成的数据和真实数据[1]。因此，在公式中，前一部分使用的是log DY(y)，表示我们希望DY(y)尽可能接近1，
        而后一部分使用的是log(1 − DY(G(x)))，表示我们希望1 − DY(G(x))尽可能接近0。
        In this formula, the first part refers to the loss of the real data, while the second part refers to the loss of the generated data. In the training of the Generative Adversarial Network (GAN),
        the goal is to make the generated data as similar as possible in appearance to the real data. Therefore, for the loss part of the real data, we hope it is as high as possible,
        indicating that the discriminator can correctly identify the real data [1]. Conversely, for the loss part of the generated data, we hope it is as low as possible,
        indicating that the discriminator has difficulty distinguishing between the generated data and the real data [1]. Therefore, in the formula, the first part uses log DY(y), indicating that we hope DY(y) is as close to 1 as possible,
        and the second part uses log(1 − DY(G(x))), indicating that we hope 1 − DY(G(x)) is as close to 0 as possible.
        """

        # 将生成的对应特征放入鉴别器中，进行判断该样本来源于哪个域 Place the generated corresponding features into the discriminator to determine which domain the sample comes from.
        # 鉴别S的特征，是否来源于T Identify the features of S and determine whether they originate from T.
        s_d_logits = D_s(latent_fea_s, training=True)
        # 鉴别t->s的特征，是否来源于T Identify the characteristics of t->s and determine whether they originate from T
        t2s_d_logits = D_s(t2s, training=True)
        # 鉴别T的特征，是否来源于S Identify the characteristics of T and determine whether they originate from S
        t_d_logits = D_t(latent_fea_t, training=True)
        # 鉴别s->t的特征是否来源于S Determine whether the characteristics of s->t originate from S
        s2t_d_logits = D_t(s2t, training=True)

        # 获得两个鉴别器的对抗损失 Obtain the adversarial loss of the two discriminators
        d_loss_fn_t, _ = tf2gan.get_adversarial_losses_fn('gan', 'd_loss_fn_t')
        d_loss_fn_s, _ = tf2gan.get_adversarial_losses_fn('gan', 'd_loss_fn_s')
        t_d_loss, s2t_d_loss = d_loss_fn_t(t_d_logits, s2t_d_logits)
        s_d_loss, t2s_d_loss = d_loss_fn_s(s_d_logits, t2s_d_logits)

        # 计算梯度惩罚损失 Calculate the gradient penalty loss
        D_s_gp = tf2gan.gradient_penalty(functools.partial(D_s, training=True), tf.convert_to_tensor(latent_fea_s), tf.convert_to_tensor(t2s), mode='none')
        D_t_gp = tf2gan.gradient_penalty(functools.partial(D_t, training=True), tf.convert_to_tensor(latent_fea_t), tf.convert_to_tensor(s2t), mode='none')

        # 总损失包括对抗损失和梯度惩罚损失 The total loss consists of adversarial loss and gradient penalty loss.
        d_t_loss = t_d_loss + s2t_d_loss
        d_s_loss = s_d_loss + t2s_d_loss
        D_loss = (d_t_loss + d_s_loss + (D_s_gp + D_t_gp) * gradient_penalty_weight) * discriminate_loss_w

        # 创建并返回模型 Create and return the model
        model = Model(inputs=[latent_fea_s, latent_fea_t, t2s, s2t],
                      outputs=[D_loss])

        return model
    
    def Discriminitor(self, ModelName):
        """
        构建一个域鉴别器模型。Build a domain discriminator model.
    
        参数:
        - ModelName: 模型的名称，用于标识和区分不同的模型实例。 The name of the model, used for identification and distinction of different model instances.
    
        返回:
        - 一个配置好的Keras模型实例，该模型可用于对输入的特征进行鉴别是否属于对应域。A pre-configured instance of a Keras model, which can be used to determine whether the input features belong to the corresponding domain.
        """
        inputData = Input(shape=(64,))   # TensorShape([None, 64])。64正好是来自特征提取器的特征长度 64 precisely corresponds to the length of the features obtained from the feature extractor.
        regRate = 0.55  # 定义正则化率 Define the regularization rate

        # 逐个定义全连接层及其激活函数 Define each fully connected layer and its activation function one by one
        fc1 = Dense(64, kernel_constraint=max_norm(regRate))(inputData)
        fc1_relued = LeakyReLU(alpha=0.05)(fc1)

        fc2 = Dense(32, kernel_constraint=max_norm(regRate))(fc1_relued)
        fc2_relued = LeakyReLU(alpha=0.05)(fc2)

        fc3 = Dense(16, kernel_constraint=max_norm(regRate))(fc2_relued)
        fc3_relued = LeakyReLU(alpha=0.05)(fc3)

        # 定义输出层，输出为二元分类的概率 Define the output layer, with the output being the probability of binary classification.
        d_out_logits = Dense(1, kernel_constraint=max_norm(regRate))(fc3_relued)

        # 返回构建好的模型 Return the constructed model
        return Model(inputs=inputData, outputs=d_out_logits, name=ModelName)
    
    def Generator(self, ModelName):
        """
        构建一个生成器模型。
        Build a generator model.
    
        参数:
        - ModelName: 模型的名称，用于标识和区分不同的模型实例。The name of the model, used for identification and distinction of different model instances.
        - dataset: 输入数据集，用于获取输入特征的维度。 The input dataset, used to obtain the dimensions of the input features.
    
        返回:
        - 一个配置好的Keras模型实例，该模型可用于生成输入特征的随机向量。
        - A pre-configured instance of a Keras model, which can be used to generate random vectors of input features.
        """

        input_main = Input(shape=(64,))

        reshaped_input = Reshape((64, 1), input_shape=(64,))(input_main)
        # Upsampling layer: increase the second dimension
        block = UpSampling1D(size=2)(reshaped_input)

        # Flatten the output to feed into a Dense layer
        block = Flatten()(block)

        # Dense layer: you can adjust the number of neurons
        block = Dense(128, activation='relu')(block)

        # Another Dense layer: bring the dimensionality up
        block = Dense(256, activation='relu')(block)

        # Final Dense layer to bring the dimensionality back down to 64
        block = Dense(64, activation='linear')(block)

        return Model(inputs=input_main, outputs=block,  name=ModelName)
    
    def FeatureExtractor(self, modelName, datasetName, Channels, Samples=1125, layers=2, kernel_s=4, filt=12, 
                         dropout=0.3, activation='relu', F1=8, D=2, kernLength=32, dropout_eeg=0.2):
        """
        构建一个特征提取器模型。
    
        参数:
        - modelName: 模型的名称，用于标识和区分不同的模型实例。 The name of the model, used for identification and distinction of different model instances.
        - datasetName: 数据集的名称，A/B。 The name of the dataset, A/B.
        - Channels: 通道数。 The number of channels.
        - Samples: 样本数，默认为1125，表示每个通道的样本数量。 The number of samples, default is 1125, indicating the number of samples for each channel.
        - layers: TCN块的层数，默认为2，决定了模型的深度。 The number of layers in the TCN blocks, default is 2, determining the depth of the model.
        - kernel_s: 卷积核大小，默认为4，表示卷积操作中卷积核的尺寸。 The size of the convolution kernel, default is 4, representing the size of the convolution kernel in the convolution operation.
        - filt: TCN块中的过滤器数量，默认为12。 The number of filters in the TCN blocks, default is 12.
        - dropout: Dropout比例，默认为0.3，用于防止过拟合。 The dropout ratio, default is 0.3, used to prevent overfitting.
        - activation: 激活函数，默认为'elu'，决定神经元的激活方式。 The activation function, default is 'elu', determining the activation method of neurons.
        - F1: 第一层的过滤器数量，默认为8。 The number of filters in the first layer, default is 8.
        - D: 过滤器数量倍增因子，默认为2，用于控制特征图的数量。 The multiplier factor for the number of filters, default is 2, used to control the number of feature maps.
        - kernLength: EEGNet中卷积核的长度，默认为32。 The length of the convolution kernel in EEGNet, default is 32.
        - dropout_eeg: EEGNet中的dropout比例，默认为0.2。 The dropout ratio in EEGNet, default is 0.2.
        返回:
        - 一个配置好的Keras模型实例，该模型可用于提取输入数据的特征。 - A pre-configured instance of a Keras model, which can be used to extract features from the input data.
        """

        input1 = Input(shape=(1, Channels, Samples))
        # 转换后[样本数，时间点，通道数，1][none, 1000+, 22, 1]
        # After conversion: [Number of samples, Time point, Number of channels, 1] [None, 1000+, 22, 1]
        input2 = Permute((3, 2, 1))(input1)
        regRate = 0.25
        numFilters = F1
        # F2基于F1和D计算，用于后续TCN块的过滤器数量配置
        # F2 is based on F1 and D calculations and is used for configuring the number of filters for the subsequent TCN blocks.
        F2 = numFilters * D

        if datasetName == 'B':
            kernLength = 16

        # 使用EEGNet模块进行初步特征提取, 输出维度为[none, 17, 1, 16]
        # The EEGNet module is used for the initial feature extraction, and the output dimension is [none, 17, 1, 16]
        EEGNet_sep = self.EEGNet(input_layer=input2, F1=F1, kernLength=kernLength, D=D, Chans=Channels, dropout=dropout_eeg)

        # outs = Flatten()(EEGNet_sep)
        
        # 从EEGNet模块输出中提取最后一维特征，作为TCN模块的输入. 输出维度为[none, 17, 16]
        # Extract the last-dimensional features from the output of the EEGNet module and use them as the input for the TCN module. The output dimension is [none, 17, 16]
        block2 = Lambda(lambda x: x[:, :, -1, :])(EEGNet_sep)

        # 通过TCN模块进行深层次特征提取 Perform deep feature extraction through the TCN module
        outs = self.TCN_block(input_layer=block2, input_dimension=F2, depth=layers, kernel_size=kernel_s,
                              filters=filt, dropout=dropout, activation=activation)

        # 将特征图展平为一维向量 Flatten the feature map into a one-dimensional vector
        outs = Flatten()(outs)

        # 配置全连接层 Configure the fully connected layer
        laten_feat = Dense(64, name='dense', kernel_constraint=max_norm(regRate))(outs)

        return Model(inputs=input1, outputs=laten_feat, name=modelName)

    def EEGNet(self, input_layer, F1=8, kernLength=64, D=2, Chans=22, dropout=0.25):
        """ EEGNet model from Lawhern et al 2018
        See details at https://arxiv.org/abs/1611.08024
        
        The original code for this model is available at: https://github.com/vlawhern/arl-eegmodels
        
            Notes
            -----
            The initial values in this model are based on the values identified by the authors
            
            References
            ----------
            .. Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon,
            S. M., Hung, C. P., & Lance, B. J. (2018).
            EEGNet: A Compact Convolutional Network for EEG-based
            Brain-Computer Interfaces.
            arXiv preprint arXiv:1611.08024.
        """
        F2 = F1*D
        # 二维时间卷积 ，输出F1=8, kernLength=32,
        block1 = Conv2D(F1, (kernLength, 1), padding='same', data_format='channels_last', use_bias=False)(input_layer)
        # 批量归一化层，用于标准化输入数据的均值和方差，以加速训练过程
        block1 = BatchNormalization(axis=-1)(block1)
        block2 = DepthwiseConv2D((1, Chans), use_bias=False,
                                 depth_multiplier=D,
                                 data_format='channels_last',
                                 depthwise_constraint=max_norm(1.))(block1)
        block2 = BatchNormalization(axis=-1)(block2)
        block2 = Activation('elu')(block2)
        block2 = AveragePooling2D((8, 1), data_format='channels_last')(block2)
        block2 = Dropout(dropout)(block2)

        block3 = SeparableConv2D(F2, (16, 1),
                                 data_format='channels_last',
                                 use_bias=False,
                                 padding='same')(block2)
        block3 = BatchNormalization(axis=-1)(block3)
        block3 = Activation('elu')(block3)
        block3 = AveragePooling2D((8, 1), data_format='channels_last')(block3)
        block3 = Dropout(dropout)(block3)
        return block3
    
    def TCN_block(self, input_layer, input_dimension, depth, kernel_size, filters, dropout, activation='relu'):
        """ TCN_block from Bai et al 2018
            Temporal Convolutional Network (TCN)

            Notes
            -----
            THe original code available at https://github.com/locuslab/TCN/blob/master/TCN/tcn.py
            This implementation has a slight modification from the original code
            and it is taken from the code by Ingolfsson et al at https://github.com/iis-eth-zurich/eeg-tcnet
            See details at https://arxiv.org/abs/2006.00622

            References
            ----------
            .. Bai, S., Kolter, J. Z., & Koltun, V. (2018).
            An empirical evaluation of generic convolutional and recurrent networks
            for sequence modeling.
            arXiv preprint arXiv:1803.01271.
        """
        # 32个过滤器，kersize 4，dilation rate = 1 ，casual padding
        block = Conv1D(filters, kernel_size=kernel_size, dilation_rate=1, activation='linear',
                       padding='causal', kernel_initializer='he_uniform')(input_layer)
        block = BatchNormalization()(block)
        block = Activation(activation)(block)
        block = Dropout(dropout)(block)
        block = Conv1D(filters, kernel_size=kernel_size, dilation_rate=1, activation='linear',
                       padding='causal', kernel_initializer='he_uniform')(block)
        block = BatchNormalization()(block)
        block = Activation(activation)(block)
        block = Dropout(dropout)(block)
        if(input_dimension != filters):
            conv = Conv1D(filters, kernel_size=1, padding='same')(input_layer)
            added = Add()([block, conv])
        else:
            added = Add()([block, input_layer])
        out = Activation(activation)(added)

        for i in range(depth-1):
            block = Conv1D(filters, kernel_size=kernel_size, dilation_rate=2**(i+1), activation='linear',
                           padding='causal', kernel_initializer='he_uniform')(out)
            block = BatchNormalization()(block)
            block = Activation(activation)(block)
            block = Dropout(dropout)(block)
            block = Conv1D(filters, kernel_size=kernel_size, dilation_rate=2**(i+1), activation='linear',
                           padding='causal', kernel_initializer='he_uniform')(block)
            block = BatchNormalization()(block)
            block = Activation(activation)(block)
            block = Dropout(dropout)(block)
            added = Add()([block, out])
            out = Activation(activation)(added)

        return out
    
    def Classifier(self, n_classes, modelName):
        """
        构建分类器模型 Build a classifier model
    
        参数:
        n_classes: 分类的类别数量，决定了输出层的神经元数量。 The number of categories for classification, which determines the number of neurons in the output layer.
        modelName: 模型的名称，用于标识和区分不同的模型。 the name of the model, used for identification and differentiation of different models.
    
        返回值:
        返回一个构建好的Keras模型实例，该模型包括输入层和输出层之间的全部层。
        Returns a constructed instance of a Keras model, which includes all the layers between the input layer and the output layer.
        """
        # 正则化率，用于防止过拟合 Regularization rate, used to prevent overfitting
        regRate = 0.5
        input = Input(shape=(64,))  # TensorShape([None, 64])。64正好是来自特征提取器的特征长度 TensorShape([None, 64]). 64 precisely corresponds to the length of the features obtained from the feature extractor.

        fc1 = Dense(64, kernel_constraint=max_norm(regRate))(input)
        fc1_relued = LeakyReLU(alpha=0.05)(fc1)

        fc2 = Dense(32, kernel_constraint=max_norm(regRate))(fc1_relued)
        fc2_relued = LeakyReLU(alpha=0.05)(fc2)

        fc3 = Dense(16, kernel_constraint=max_norm(regRate))(fc2_relued)
        fc3_relued = LeakyReLU(alpha=0.05)(fc3)

        # 定义输出层，使用softmax激活函数，用于输出类别概率 Define the output layer, using the softmax activation function, for outputting the probability of each category.
        d_out_logits = Dense(n_classes, kernel_constraint=max_norm(regRate))(fc3_relued)
        d_out_prob = Activation('softmax')(d_out_logits)

        return Model(inputs=input, outputs=[d_out_prob, d_out_logits], name=modelName)


    def CombinedModel(self, Gs2t, Gt2s, D_s, D_t, feature_extractor, classifier, cycle_loss_w, identity_loss_w,
                      classification_loss_w, generation_loss_w, n_classes, in_chans, in_samples=1125):
        """
        构建组合模型 Build a feature extractor model.
    
        参数:
        Gs2t: 源域到目标域的生成器模型。 Generator model from the source domain to the target domain.
        Gt2s: 目标域到源域的生成器模型。 Generator model from the target domain to the source domain.
        D_s: 源域判别器模型。 Discriminator model for the source domain.
        D_t: 目标域判别器模型。 Discriminator model for the target domain.
        feature_extractor: 特征提取器模型。 Feature extractor model.
        classifier: 分类器模型。 Classifier model.
        cycle_loss_w: 循环损失权重。 Weight for the cycle loss.
        identity_loss_w: 身份损失权重。 Weight for the identity loss.
        classfication_loss_w: 分类损失权重。 Weight for the classification loss.
        n_classes: 分类的类别数量。 Number of classification categories.
        in_chans: 通道数。 Number of channels.
        in_samples: 输入样本数。 Number of input samples.
        """

        # 一个batch中源域和目标域样本数目一致，都是从训练集中取得样本
        # In a batch, the number of samples from the source domain and the target domain is the same, and they are all obtained from the training set.
        input_s = Input(shape=(1, in_chans, in_samples))   # TensorShape([None, 1, 22, 1125])
        input_t = Input(shape=(1, in_chans, in_samples))   # TensorShape([None, 1, 22, 1125])
        input_s_true_label = Input(shape=(n_classes,))     # TensorShape([n_class, None])
        input_t_true_label = Input(shape=(n_classes,))     # TensorShape([n_class, None])

        # 得到生成器损失函数 Obtained the generator loss function
        _, g_loss_fn_s2t = tf2gan.get_adversarial_losses_fn('gan', 'g_loss_fn_s2t')
        _, g_loss_fn_t2s = tf2gan.get_adversarial_losses_fn('gan', 'g_loss_fn_t2s')

        # 得到循环损失和身份损失函数，计算真实特征和转换回的特征之差差的绝对差值的平均值
        # Obtain the cycle loss and identity loss functions, and calculate the average value of the absolute differences between the true features and the transformed features.
        cycle_loss_fn_s2t2s = tf.losses.MeanAbsoluteError(name='cycle_loss_fn_s2t2s')
        cycle_loss_fn_t2s2t = tf.losses.MeanAbsoluteError(name='cycle_loss_fn_t2s2t')
        identity_loss_fn_s2s = tf.losses.MeanAbsoluteError(name='identity_loss_fn_s2s')
        identity_loss_fn_t2t = tf.losses.MeanAbsoluteError(name='identity_loss_fn_t2t')

        # 首先进行特征提取 First, perform feature extraction
        latent_feat_t = feature_extractor(input_t)
        latent_feat_s = feature_extractor(input_s)

        # 源域和目标域特征经过生成器做转换 The features of the source domain and the target domain are transformed through the generator.
        s2t = Gs2t(latent_feat_s)
        t2s = Gt2s(latent_feat_t)
        s2t2s = Gt2s(s2t)
        t2s2t = Gs2t(t2s)
        s2s = Gt2s(latent_feat_s)
        t2t = Gs2t(latent_feat_t)

        # 鉴别器鉴别特征来自哪个域 The discriminator determines which domain the distinguishing features come from.
        t2s_d_logits = D_s(t2s)
        s2t_d_logits = D_t(s2t)

        # 对相应的特征进行分类 Classify the corresponding features
        prob_s, logit_s = classifier(latent_feat_s)
        prob_t, logit_t = classifier(latent_feat_t)

        # 得到生成器损失 Obtained generator loss
        s2t_g_loss = g_loss_fn_s2t(s2t_d_logits)
        t2s_g_loss = g_loss_fn_t2s(t2s_d_logits)

        # 得到循环损失 Obtained the cycle loss
        s2t2s_cycle_loss = cycle_loss_fn_s2t2s(latent_feat_s, s2t2s)
        t2s2t_cycle_loss = cycle_loss_fn_t2s2t(latent_feat_t, t2s2t)

        # 得到一致性损失 Obtained consistency loss
        s2s_id_loss = identity_loss_fn_s2s(latent_feat_s, s2s)
        t2t_id_loss = identity_loss_fn_t2t(latent_feat_t, t2t)

        # 分类器损失 Classifier loss
        classification_loss_s = categorical_crossentropy(input_s_true_label, prob_s, name='classification_loss_s')
        classification_loss_t = categorical_crossentropy(input_t_true_label, prob_t, name='classification_loss_t')

        # classification_loss_s = CategoricalCrossentropy(name='classification_loss_s')(input_s_true_label, prob_s)*64
        # classification_loss_t = CategoricalCrossentropy(name='classification_loss_t')(input_t_true_label, prob_t)*64
        #                                               分类结果交叉熵损失                                         目标特征的分类结果交叉熵损失
        classification_loss = (classification_loss_s + classification_loss_t)
        classification_loss = tf.reduce_sum(classification_loss)
        # classification_loss = tf.reduce_mean(classification_loss_s) + tf.reduce_mean(classification_loss_t)

        # 得到综合损失
        #          由鉴别器得到的生成器损失之和                           两个转换标签的循环损失之和 X 循环损失权值                  一致性损失之和 X 一致性损失权值                 分类损失 x 分类器权重
        loss_sum = (s2t_g_loss + t2s_g_loss)*generation_loss_w + (s2t2s_cycle_loss + t2s2t_cycle_loss) * cycle_loss_w + (s2s_id_loss + t2t_id_loss) * identity_loss_w + classification_loss * classification_loss_w

        # validity_s用来计算对抗误差，prob_s和prob_t用来计算源域和目标域的分类误差
        # "validity_s" is used to calculate the adversarial error, while "prob_s" and "prob_t" are used to calculate the classification errors of the source domain and the target domain.
        model = Model(inputs=[input_s, input_t, input_s_true_label, input_t_true_label],
                      outputs=[loss_sum, latent_feat_s, latent_feat_t, t2s, s2t, prob_t, prob_s],
                      name="CombinedModel")

        return model

    def dummy_loss(self, y_true, y_pred):
        """
        Return the model's output directly
        """
        return y_pred
    