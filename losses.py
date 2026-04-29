import functools
import tf2gan
import tensorflow as tf
from tensorflow.keras.losses import categorical_crossentropy, MeanAbsoluteError


def Loss_DiscriminitorCombied(t_d_logits, s2t_d_logits, s_d_logits, t2s_d_logits, D_s_gp, D_t_gp, gradient_penalty_weight=0.1):
    # 获得两个鉴别器的对抗损失
    d_loss_fn, _ = tf2gan.get_adversarial_losses_fn('gan', 'Loss_DiscriminitorCombied')
    t_d_loss, s2t_d_loss = d_loss_fn(t_d_logits, s2t_d_logits)
    s_d_loss, t2s_d_loss = d_loss_fn(s_d_logits, t2s_d_logits)

    # 总损失包括对抗损失和梯度惩罚损失
    D_loss = (s_d_loss + t2s_d_loss) + (t_d_loss + s2t_d_loss) + (D_s_gp + D_t_gp) * gradient_penalty_weight

    return D_loss


def Loss_CombinedModel(latent_feat_s, latent_feat_t, t2s, s2t, s2t2s, t2s2t, s2s, t2t, prob_t, prob_s,
                      s2t_d_logits, t2s_d_logits, input_s_true_label, input_t_true_label,
                      cycle_loss_w, identity_loss_w, classfication_loss_w):
    # 得到生成器损失函数
    _, g_loss_fn = tf2gan.get_adversarial_losses_fn('gan', 'Loss_CombinedModel')

    # 得到循环损失和身份损失函数，计算真实特征和转换回的特征之差差的绝对差值的平均值
    cycle_loss_fn = tf.losses.MeanAbsoluteError()
    identity_loss_fn = tf.losses.MeanAbsoluteError()

    # 得到生成器损失
    s2t_g_loss = g_loss_fn(s2t_d_logits)
    t2s_g_loss = g_loss_fn(t2s_d_logits)

    # 得到循环损失
    s2t2s_cycle_loss = cycle_loss_fn(latent_feat_s, s2t2s)
    t2s2t_cycle_loss = cycle_loss_fn(latent_feat_t, t2s2t)

    # 得到一致性损失
    s2s_id_loss = identity_loss_fn(latent_feat_s, s2s)
    t2t_id_loss = identity_loss_fn(latent_feat_t, t2t)

    # 分类器损失
    #                                               分类结果交叉熵损失                                         目标特征的分类结果交叉熵损失
    classification_loss = categorical_crossentropy(input_s_true_label, prob_s) + categorical_crossentropy(
        input_t_true_label, prob_t)
    classification_loss = tf.reduce_sum(classification_loss)

    # 得到综合损失
    #          由鉴别器得到的生成器损失之和                两个转换标签的循环损失之和 X 循环损失权值                  一致性损失之和 X 一致性损失权值                 分类损失 x 分类器权重
    loss_sum = (s2t_g_loss + t2s_g_loss) + (s2t2s_cycle_loss + t2s2t_cycle_loss) * cycle_loss_w + (
                s2s_id_loss + t2t_id_loss) * identity_loss_w + classification_loss * classfication_loss_w
    return loss_sum

