import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):

    def __init__(
        self,
        smooth=1e-6,
        include_background=True,
        ignore_index=-100
    ):
        super().__init__()

        self.smooth = smooth
        self.ignore_index = ignore_index
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:

        num_classes = logits.shape[1]

        probs = F.softmax(logits, dim=1)

        valid = target != self.ignore_index


        tgt = target.clone()
        tgt[~valid] = 0

        onehot = F.one_hot(
            tgt,
            num_classes,
        ).permute(0,3,1,2).float()

        mask = valid.unsqueeze(1).float()

        probs = probs * mask
        onehot = onehot * mask

        dims = (0,2,3)

        intersection = (probs * onehot).sum(dims)

        denominator = (
            probs.sum(dims)
            +
            onehot.sum(dims)
        )

        dice = (
            2*intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        # Phase 2 Exp 3 (Correctness): Zero the Dice loss for absent classes.
        #
        # Problem with old present-class masking: absent classes were excluded
        # from the mean denominator entirely, which disproportionately scaled up
        # gradients for the included classes and starved rare minority classes of
        # learning signal when local batches never sampled them.
        #
        # Correct fix: compute Dice for ALL non-background classes, but clamp
        # the Dice score to 1.0 for absent classes → loss_c = 1 - 1 = 0.
        # This keeps the mean denominator stable (all classes contribute) while
        # ensuring absent classes neither add nor subtract from the total loss.
        #
        # When a class IS present, its real Dice (< 1) contributes normally.
        # When a class is ABSENT, loss_c = 0 → no gradient for that class,
        # but the mean denominator stays at num_damage_classes, keeping gradient
        # scales stable across rounds.
        gt_present = onehot.sum(dim=(0, 2, 3)) > 0   # True for classes with GT pixels
        dice = torch.where(gt_present, dice, torch.ones_like(dice))   # absent → dice=1 → loss=0

        if not self.include_background:
            dice = dice[1:]   # drop background

        if dice.numel() == 0:
            return logits.new_tensor(0.)

        return 1.0 - dice.mean()