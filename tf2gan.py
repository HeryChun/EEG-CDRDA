

import tensorflow as tf


def get_adversarial_losses_fn(mode, name):
    """
    返回相应的对抗损失函数
    :param mode: 模型名称
    :param name: 损失层名称
    """
    if mode == 'gan':
        return get_gan_losses_fn(name)
    # elif mode == 'hinge_v1':
    #     return get_hinge_v1_losses_fn()
    # elif mode == 'hinge_v2':
    #     return get_hinge_v2_losses_fn()
    # elif mode == 'lsgan':
    #     return get_lsgan_losses_fn()
    # elif mode == 'wgan':
    #     return get_wgan_losses_fn()


def get_gan_losses_fn(name):
    """
    获取生成器（Generator）和判别器（Discriminator）的损失函数。

    创造一个二进制交叉熵损失函数用于计算损失。此函数返回两个损失函数：
    1. 鉴别器损失函数（d_loss_fn）：用于计算真实样本和伪造样本的损失。
    2. 生成器损失函数（g_loss_fn）：用于计算生成器产生的伪造样本的损失。

    :param name: 损失曾名称

    返回:
        d_loss_fn: 判别器损失函数，接收真实样本的预测值和伪造样本的预测值作为输入，返回真实样本和伪造样本的损失。
        g_loss_fn: 生成器损失函数，接收伪造样本的预测值作为输入，返回伪造样本的损失。
    """

    # 判别器损失
    def d_loss_fn(r_logit, f_logit):
        # 初始化一个二进制交叉熵损失函数，并通过 `from_logits=True` 参数指示输入的预测值是否已通过 sigmoid 函数。
        bce_r = tf.losses.BinaryCrossentropy(from_logits=True, name=name+'_r')
        bce_f = tf.losses.BinaryCrossentropy(from_logits=True, name=name+'_f')
        # 这是鉴别器自己的损失，我们希望他的预测值尽可能接近于 1。即对自己域的数据分类正确
        r_loss = bce_r(tf.ones_like(r_logit), r_logit)
        f_loss = bce_f(tf.zeros_like(f_logit), f_logit)
        return r_loss, f_loss

    # 生成器损失，f_logit为鉴别器结果，与1计算交叉熵损失
    def g_loss_fn(f_logit):
        # 初始化一个二进制交叉熵损失函数，并通过 `from_logits=True` 参数指示输入的预测值是否已通过 sigmoid 函数。
        bce = tf.losses.BinaryCrossentropy(from_logits=True, name=name)
        f_loss = bce(tf.ones_like(f_logit), f_logit)
        return f_loss

    return d_loss_fn, g_loss_fn

def gradient_penalty(f, real, fake, mode):
    def _gradient_penalty(f, real, fake=None):
        def _interpolate(a, b=None):
            if b is None:   # interpolation in DRAGAN
                beta = tf.random.uniform(shape=tf.shape(a), minval=0., maxval=1.)
                b = a + 0.5 * tf.math.reduce_std(a) * beta
            shape = [tf.shape(a)[0]] + [1] * (a.shape.ndims - 1)
            alpha = tf.random.uniform(shape=shape, minval=0., maxval=1.)
            inter = a + alpha * (b - a)
            inter.set_shape(a.shape)
            return inter

        x = _interpolate(real, fake)
        with tf.GradientTape() as t:
            t.watch(x)
            pred = f(x)
        grad = t.gradient(pred, x)
        norm = tf.norm(tf.reshape(grad, [tf.shape(grad)[0], -1]), axis=1)
        gp = tf.reduce_mean((norm - 1.)**2)

        return gp

    if mode == 'none':
        gp = tf.constant(0, dtype=real.dtype)
    elif mode == 'dragan':
        gp = _gradient_penalty(f, real)
    elif mode == 'wgan-gp':
        gp = _gradient_penalty(f, real, fake)

    return gp