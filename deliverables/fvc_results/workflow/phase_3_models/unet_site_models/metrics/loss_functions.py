import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def _zero_loss_like(outputs):
    return outputs.sum() * 0.0


class DiceLoss(nn.Module):
    def __init__(self, smooth=1, ignore_index=-1):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, outputs, targets):
        # Create a mask to ignore specified indices (e.g., NaN or background)
        valid_mask = (targets != self.ignore_index)

        # Flatten the targets and outputs for masking and computation
        outputs = outputs.permute(0, 2, 3, 1).reshape(-1, outputs.size(1))  # Shape: [batch_size * height * width, num_classes]
        targets = targets.view(-1)  # Shape: [batch_size * height * width]

        # Apply the valid mask
        outputs = outputs[valid_mask.view(-1)]
        # targets = targets[valid_mask.view(-1)]
        targets = targets[valid_mask.view(-1)].long() 

        if targets.numel() == 0:
            return _zero_loss_like(outputs)

        # Convert targets to one-hot encoding
        num_classes = outputs.size(1)
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).float()

        # Apply softmax to outputs to get class probabilities
        outputs = torch.softmax(outputs, dim=1)

        # Compute intersection and union
        intersection = (outputs * targets_one_hot).sum(dim=0)
        dice_denominator = outputs.sum(dim=0) + targets_one_hot.sum(dim=0)

        # Compute Dice score
        dice_score = (2. * intersection + self.smooth) / (dice_denominator + self.smooth)

        # Dice loss is 1 minus the Dice score
        dice_loss = 1 - dice_score.mean()

        return dice_loss


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, ignore_index=-1):
        super(FocalLoss, self).__init__()
        # alpha can be either:
        # - scalar (float/int): global multiplier
        # - per-class weights (list/tuple/torch.Tensor of shape [num_classes])
        if isinstance(alpha, (list, tuple)):
            alpha = torch.tensor(alpha, dtype=torch.float)
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, outputs, targets):
        # Create a mask to ignore NaN values (or the specified ignore_index)
        valid_mask = (targets != self.ignore_index)

        # Flatten the tensors to apply the mask
        outputs = outputs.permute(0, 2, 3, 1).reshape(-1, outputs.size(1))  # Shape: [batch_size * height * width, num_classes]
        targets = targets.view(-1)  # Shape: [batch_size * height * width]

        # Apply the valid mask
        outputs = outputs[valid_mask.view(-1)]
        targets = targets[valid_mask.view(-1)]

        if targets.numel() == 0:
            return _zero_loss_like(outputs)
        

        # Compute cross entropy loss.
        # If alpha is a per-class vector, use it as CrossEntropy weight.
        ce_weight = None
        if torch.is_tensor(self.alpha):
            ce_weight = self.alpha.to(outputs.device, dtype=torch.float)

        logpt = F.cross_entropy(
            outputs,
            targets,
            reduction='none',
            weight=ce_weight,
            ignore_index=self.ignore_index,
        )
        pt = torch.exp(-logpt)

        # Apply Focal Loss formula
        if torch.is_tensor(self.alpha):
            # Per-class weighting already applied in cross-entropy.
            focal_loss = ((1 - pt) ** self.gamma) * logpt
        else:
            focal_loss = self.alpha * ((1 - pt) ** self.gamma) * logpt

        return focal_loss.mean()



'''
The alpha parameter controls the weighting between Focal Loss and Dice Loss in the combined loss function.
alpha=0.8: This gives 80% of the total loss weight to Focal Loss and 20% to Dice Loss. 
This setup is useful if you find that Focal Loss is generally performing better, 
but you still want to retain some influence from Dice Loss, 
especially for cases involving boundary accuracy or small objects.
'''
class CombinedDiceFocalLoss(nn.Module):  #alpha=0.5
    def __init__(self, alpha=0.8, gamma=2, smooth=1, ignore_index=-1):
        super(CombinedDiceFocalLoss, self).__init__()
        self.dice_loss = DiceLoss(smooth=smooth, ignore_index=ignore_index)
        self.focal_loss = FocalLoss(alpha=1, gamma=gamma, ignore_index=ignore_index)
        self.alpha = alpha

    def forward(self, outputs, targets):
        dice_loss = self.dice_loss(outputs, targets)
        focal_loss = self.focal_loss(outputs, targets)
        combined_loss = self.alpha * focal_loss + (1 - self.alpha) * dice_loss
        return combined_loss


class IoULoss(nn.Module):
    def __init__(self, smooth=1):
        super(IoULoss, self).__init__()
        self.smooth = smooth

    def forward(self, outputs, targets):
        outputs = outputs.contiguous()
        targets = targets.contiguous()
        
        intersection = (outputs * targets).sum(dim=2).sum(dim=2)
        union = outputs.sum(dim=2).sum(dim=2) + targets.sum(dim=2).sum(dim=2) - intersection
        iou = (intersection + self.smooth) / (union + self.smooth)
        
        return 1 - iou.mean()


class WeightedCrossEntropyLoss(nn.Module):
    def __init__(self, weights=None, device='cpu', ignore_index=-1):
        super(WeightedCrossEntropyLoss, self).__init__()
        self.device = device
        self.weights = weights.to(self.device) if weights is not None else None
        self.ignore_index = ignore_index

    def forward(self, outputs, targets):
        if self.weights is not None:
            self.weights = self.weights.to(outputs.device)
        valid_mask = (targets != self.ignore_index)
        if not valid_mask.any():
            return _zero_loss_like(outputs)
        loss = nn.CrossEntropyLoss(weight=self.weights, ignore_index=self.ignore_index)(outputs, targets)
        return loss

# Calculate class weights based on class frequencies
def calculate_class_weights(class_frequencies, device):
    class_weights = 1.0 / class_frequencies
    class_weights = class_weights / class_weights.sum() * len(class_frequencies)
    return torch.tensor(class_weights, dtype=torch.float).to(device)

# Save the calculated class weights to a text file
def save_class_weights_to_file(class_weights, file_path):
    with open(file_path, 'w') as file:
        for weight in class_weights.cpu().numpy():
            file.write(f"{weight}\n")


class SenescenceAwareLoss(nn.Module):
    """
    Confusion-aware loss for semi-arid FVC segmentation.
    It keeps the base criterion, then adds soft penalties for probability mass assigned
    to the most problematic confusion channels.
    
    Args:
        base_criterion: Base loss function (e.g., FocalLoss, CrossEntropyLoss)
        alpha_pv_npv: Weight multiplier for PV<->NPV confusion
        alpha_npv_be: Weight multiplier for NPV->BE confusion
        alpha_be_npv: Optional weight multiplier for BE->NPV confusion
        use_soft_penalty: If True, penalize confusing class probabilities instead of only argmax errors
        be_class_idx: Index of BE class (default: 0)
        pv_class_idx: Index of PV class (default: 2)
        npv_class_idx: Index of NPV class (default: 1)
        ignore_index: Index to ignore in loss calculation (default: -1)
    """
    def __init__(
        self,
        base_criterion,
        alpha_pv_npv=2.0,
        alpha_npv_be=3.0,
        alpha_be_npv=0.0,
        use_soft_penalty=True,
        be_class_idx=0,
        pv_class_idx=2,
        npv_class_idx=1,
        ignore_index=-1,
    ):
        super(SenescenceAwareLoss, self).__init__()
        self.base_criterion = base_criterion
        self.alpha_pv_npv = alpha_pv_npv
        self.alpha_npv_be = alpha_npv_be
        self.alpha_be_npv = alpha_be_npv
        self.use_soft_penalty = use_soft_penalty
        self.be_idx = be_class_idx
        self.pv_idx = pv_class_idx
        self.npv_idx = npv_class_idx
        self.ignore_index = ignore_index

    def _masked_mean(self, values, mask, device):
        if mask.any():
            return values[mask].mean()
        return torch.tensor(0.0, device=device)
    
    def forward(self, outputs, targets):
        # Base loss
        base_loss = self.base_criterion(outputs, targets)

        # Create valid mask (ignore -1 values)
        valid_mask = (targets != self.ignore_index)

        if not valid_mask.any():
            return base_loss

        if self.use_soft_penalty:
            probs = torch.softmax(outputs, dim=1)

            pv_mask = valid_mask & (targets == self.pv_idx)
            npv_mask = valid_mask & (targets == self.npv_idx)
            be_mask = valid_mask & (targets == self.be_idx)

            pv_to_npv = self._masked_mean(probs[:, self.npv_idx, :, :], pv_mask, outputs.device)
            npv_to_pv = self._masked_mean(probs[:, self.pv_idx, :, :], npv_mask, outputs.device)
            npv_to_be = self._masked_mean(probs[:, self.be_idx, :, :], npv_mask, outputs.device)
            be_to_npv = self._masked_mean(probs[:, self.npv_idx, :, :], be_mask, outputs.device)

            pv_npv_penalty = 0.5 * (pv_to_npv + npv_to_pv)
            confusion_penalty = (
                self.alpha_pv_npv * pv_npv_penalty
                + self.alpha_npv_be * npv_to_be
                + self.alpha_be_npv * be_to_npv
            )
            return base_loss + confusion_penalty

        preds = torch.argmax(outputs, dim=1)
        pv_as_npv = valid_mask & (targets == self.pv_idx) & (preds == self.npv_idx)
        npv_as_pv = valid_mask & (targets == self.npv_idx) & (preds == self.pv_idx)
        npv_as_be = valid_mask & (targets == self.npv_idx) & (preds == self.be_idx)
        be_as_npv = valid_mask & (targets == self.be_idx) & (preds == self.npv_idx)

        total_valid = valid_mask.float().sum()
        confusion_penalty = (
            self.alpha_pv_npv * (pv_as_npv.float().sum() + npv_as_pv.float().sum())
            + self.alpha_npv_be * npv_as_be.float().sum()
            + self.alpha_be_npv * be_as_npv.float().sum()
        ) / total_valid
        return base_loss + confusion_penalty