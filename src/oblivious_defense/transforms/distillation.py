import torch
import torch.nn.functional as F

from ..training.trainer import train_model


def distill(model, ctx, epochs=None, fraction=1.0):
    """Knowledge distillation (Hinton et al., 2015): train a freshly initialized, smaller network (ctx.new_student)
    to match the received model's softened outputs on the defender's clean data of the classes that model was
    trained on. None of the received weights are kept, so a backdoor can only pass through what the received model
    answers on clean inputs.

    loss = alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * cross-entropy with the clean labels."""
    cfg = {k: v for k, v in ctx.distill_cfg.items() if k != "student"}
    temperature, alpha = cfg.pop("temperature"), cfg.pop("alpha")
    if epochs is not None:
        cfg["epochs"] = epochs
    teacher, student = model.eval(), ctx.new_student()
    x, y = ctx.defender_data(fraction, known_only=True)

    def distillation_loss(student, xb, yb):
        with torch.no_grad():
            teacher_logits = teacher(xb).float()
        logits = student(xb).float()
        soft = F.kl_div(F.log_softmax(logits / temperature, 1), F.softmax(teacher_logits / temperature, 1),
                        reduction="batchmean") * temperature ** 2
        return alpha * soft + (1 - alpha) * F.cross_entropy(logits, yb)

    train_model(student, x, y, cfg, augment=ctx.augment, loss_fn=distillation_loss, seed=ctx.seed, verbose=False)
    return student.requires_grad_(True)
