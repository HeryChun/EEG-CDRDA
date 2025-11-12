import functools
import tf2gan
import tensorflow as tf
from tensorflow.keras.losses import categorical_crossentropy, MeanAbsoluteError


def Loss_DiscriminitorCombied(t_d_logits, s2t_d_logits, s_d_logits, t2s_d_logits, D_s_gp, D_t_gp, gradient_penalty_weight=0.1):
    # Gain the adv loss of two discriminators
    d_loss_fn, _ = tf2gan.get_adversarial_losses_fn('gan', 'Loss_DiscriminitorCombied')
    t_d_loss, s2t_d_loss = d_loss_fn(t_d_logits, s2t_d_logits)
    s_d_loss, t2s_d_loss = d_loss_fn(s_d_logits, t2s_d_logits)

    # The total loss includes adv loss and gradient penalty loss
    D_loss = (s_d_loss + t2s_d_loss) + (t_d_loss + s2t_d_loss) + (D_s_gp + D_t_gp) * gradient_penalty_weight

    return D_loss


def Loss_CombinedModel(latent_feat_s, latent_feat_t, t2s, s2t, s2t2s, t2s2t, s2s, t2t, prob_t, prob_s,
                      s2t_d_logits, t2s_d_logits, input_s_true_label, input_t_true_label,
                      cycle_loss_w, identity_loss_w, classfication_loss_w):
    # get the function of generator loss
    _, g_loss_fn = tf2gan.get_adversarial_losses_fn('gan', 'Loss_CombinedModel')

    # get cyc loss and specific Loss. Calculate the average of the absolute difference between the real feature and the converted back feature
    cycle_loss_fn = tf.losses.MeanAbsoluteError()
    identity_loss_fn = tf.losses.MeanAbsoluteError()

    # get generator loss
    s2t_g_loss = g_loss_fn(s2t_d_logits)
    t2s_g_loss = g_loss_fn(t2s_d_logits)

    # get cyc loss
    s2t2s_cycle_loss = cycle_loss_fn(latent_feat_s, s2t2s)
    t2s2t_cycle_loss = cycle_loss_fn(latent_feat_t, t2s2t)

    # get specific loss
    s2s_id_loss = identity_loss_fn(latent_feat_s, s2s)
    t2t_id_loss = identity_loss_fn(latent_feat_t, t2t)

    # classification loss
    classification_loss = categorical_crossentropy(input_s_true_label, prob_s) + categorical_crossentropy(
        input_t_true_label, prob_t)
    classification_loss = tf.reduce_sum(classification_loss)

    # total loss
    loss_sum = (s2t_g_loss + t2s_g_loss) + (s2t2s_cycle_loss + t2s2t_cycle_loss) * cycle_loss_w + (
                s2s_id_loss + t2t_id_loss) * identity_loss_w + classification_loss * classfication_loss_w
    return loss_sum

