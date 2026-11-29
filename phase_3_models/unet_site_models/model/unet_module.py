
# 1. Imports
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import pytorch_lightning as pl

import numpy as np
import matplotlib.pyplot as plt

import config_param
from model.unet_model_architecture import UNetModel

import dataset.data_loaders_fold_blockcross_subsampling as utils
from dataset.calperum_dataset import CalperumDataset
##change to this when main.py or main_subsampling.py
# from dataset.calperum_dataset_main import CalperumDataset

# # PyTorch TensorBoard support
# from torch.utils.tensorboard import SummaryWriter
import torchmetrics
import torch.nn.functional as F
from torchmetrics import JaccardIndex
from model.spectral_spatial_transformer import SpectralSpatialTransformerUNet
from model.ss3fcn import SS3FCN
# from dataset.data_augmentation import get_transform 


############# 3_TRAINING MODULE ##############
'''Using PyTorch Lightning simplifies the training loop, validation, and testing procedures.
'''
# 4. PyTorch Lightning Module
class UNetModule(pl.LightningModule):
    def __init__(self, use_spectral_adapter=True, se_reduction_ratio=4):
        super(UNetModule, self).__init__()
        self.model_architecture = os.getenv("MODEL_ARCHITECTURE", "unet").strip().lower()
        if self.model_architecture == "spectral_spatial_transformer":
            self.model = SpectralSpatialTransformerUNet(
                in_channels=config_param.IN_CHANNELS,
                out_channels=config_param.OUT_CHANNELS,
            )
        elif self.model_architecture == "ss3fcn":
            self.model = SS3FCN(
                in_channels=config_param.IN_CHANNELS,
                out_channels=config_param.OUT_CHANNELS,
            )
        elif self.model_architecture == "unet":
            self.model = UNetModel(
                in_channels=config_param.IN_CHANNELS,
                out_channels=config_param.OUT_CHANNELS,
                features=config_param.UNET_FEATURES,
                use_spectral_adapter=config_param.USE_SPECTRAL_ADAPTER,
                se_reduction_ratio=config_param.SE_REDUCTION_RATIO,
                adapter_out_channels=config_param.SPECTRAL_EMBED_DIM,
                adapter_type=config_param.SPECTRAL_ENCODER_TYPE,
                use_hierarchical_spectral_attention=config_param.USE_HIERARCHICAL_SPECTRAL_ATTENTION,
                use_spectral_fusion=config_param.USE_SPECTRAL_FUSION,
                use_structure_head=getattr(config_param, 'USE_STRUCTURE_HEAD', False),
                structure_classes=getattr(config_param, 'STRUCTURE_CLASSES', 5),
                use_instance_head=getattr(config_param, 'USE_INSTANCE_HEAD', False),
            )
        else:
            raise ValueError(
                "MODEL_ARCHITECTURE must be 'unet', 'spectral_spatial_transformer', "
                "or 'ss3fcn'; "
                f"got {self.model_architecture!r}."
            )
        self.learning_rate = config_param.LEARNING_RATE
        # Store spectral attention weights for analysis
        self.spectral_attention_history = []
        _fvc_w = getattr(config_param, 'FVC_CLASS_WEIGHTS', None)
        _use_profile_criterion = os.getenv("USE_PROFILE_CRITERION", "0").strip().lower() in {
            "1", "true", "yes", "y", "on"
        }
        if config_param.MODEL_VARIANT == "M1" or _use_profile_criterion:
            self.criterion = config_param.CRITERION
        elif _fvc_w is not None:
            self.criterion = nn.CrossEntropyLoss(
                weight=torch.tensor(_fvc_w, dtype=torch.float),
                ignore_index=-1,
            )
        else:
            self.criterion = config_param.CRITERION
        self.batch_size = config_param.BATCH_SIZE
        self.num_workers = config_param.NUM_WORKERS
        self.image_folder = config_param.IMAGE_FOLDER
        self.mask_folder = config_param.MASK_FOLDER
        self.transform = config_param.DATA_TRANSFORM
        
        # Initialize metrics for detailed evaluation
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=config_param.OUT_CHANNELS, ignore_index=-1)
        self.precision = torchmetrics.Precision(task="multiclass", num_classes=config_param.OUT_CHANNELS, average='none', ignore_index=-1)
        self.recall = torchmetrics.Recall(task="multiclass", num_classes=config_param.OUT_CHANNELS, average='none', ignore_index=-1)
        self.f1_score = torchmetrics.F1Score(task="multiclass", num_classes=config_param.OUT_CHANNELS, ignore_index=-1, average='none')
        self.iou = JaccardIndex(task="multiclass", num_classes=config_param.OUT_CHANNELS, ignore_index=-1, average='none')

        self.use_structure_head = getattr(config_param, 'USE_STRUCTURE_HEAD', False)
        if self.use_structure_head:
            n_struct = getattr(config_param, 'STRUCTURE_CLASSES', 5)
            self.structure_loss_weight = getattr(config_param, 'STRUCTURE_LOSS_WEIGHT', 0.5)
            _struct_w = getattr(config_param, 'STRUCTURE_CLASS_WEIGHTS', None)
            self.structure_criterion = nn.CrossEntropyLoss(
                weight=torch.tensor(_struct_w, dtype=torch.float) if _struct_w is not None else None,
                ignore_index=-1,
            )
            self.structure_iou = JaccardIndex(task="multiclass", num_classes=n_struct, ignore_index=-1, average='none')
            self.structure_f1 = torchmetrics.F1Score(task="multiclass", num_classes=n_struct, ignore_index=-1, average='none')

        self.use_instance_head = getattr(config_param, 'USE_INSTANCE_HEAD', False)
        if self.use_instance_head:
            self.center_loss_weight = getattr(config_param, 'INSTANCE_CENTER_LOSS_WEIGHT', 200.0)
            self.offset_loss_weight = getattr(config_param, 'INSTANCE_OFFSET_LOSS_WEIGHT', 0.01)

    def _unpack_batch(self, batch):
        """Return (images, fvc_masks, structure_masks, centers, offsets). Missing items are None."""
        n = len(batch)
        if n == 5:
            return batch[0], batch[1], batch[2], batch[3], batch[4]
        if n == 4:
            return batch[0], batch[1], None, batch[2], batch[3]
        if n == 3:
            return batch[0], batch[1], batch[2], None, None
        return batch[0], batch[1], None, None, None

    @staticmethod
    def _center_focal_loss(pred, target):
        """CenterNet-style focal MSE: down-weights easy negatives."""
        pos = (target == 1.0).float()
        neg = (target < 1.0).float()
        neg_weights = (1.0 - target).pow(4)
        loss = pos * (pred - 1.0).pow(2) + neg * neg_weights * pred.pow(2)
        return loss.mean()

    @staticmethod
    def _offset_l1_loss(pred, target, fg_mask):
        """L1 loss on foreground pixels only."""
        fg = fg_mask.unsqueeze(1).float()
        loss = (torch.abs(pred - target) * fg).sum()
        denom = fg.sum() * 2.0 + 1e-6
        return loss / denom

    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.float()
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, masks, structure_masks, centers, offsets = self._unpack_batch(batch)
        outputs = self(images)

        structure_logits = pred_center = pred_offset = None
        if isinstance(outputs, tuple):
            if len(outputs) == 4:
                semantic_logits, structure_logits, pred_center, pred_offset = outputs
            elif len(outputs) == 3:
                semantic_logits, pred_center, pred_offset = outputs
            else:
                semantic_logits, structure_logits = outputs
        else:
            semantic_logits = outputs

        preds = torch.argmax(semantic_logits, dim=1)
        loss = self.criterion(semantic_logits, masks.squeeze(1).long())

        if structure_logits is not None and structure_masks is not None:
            struct_loss = self.structure_criterion(structure_logits, structure_masks.squeeze(1).long())
            loss = loss + self.structure_loss_weight * struct_loss
            struct_preds = torch.argmax(structure_logits, dim=1)
            self.log('train_struct_loss', struct_loss, on_step=False, on_epoch=True, prog_bar=False)
            self.log('train_struct_iou', self.structure_iou(struct_preds, structure_masks.squeeze(1)), on_epoch=True, prog_bar=False)
            self.log('train_struct_f1', self.structure_f1(struct_preds, structure_masks.squeeze(1)), on_epoch=True, prog_bar=False)

        if pred_center is not None and centers is not None:
            fg_mask = centers > 0.01
            center_loss = self._center_focal_loss(pred_center.squeeze(1), centers)
            offset_loss = self._offset_l1_loss(pred_offset, offsets, fg_mask)
            loss = loss + self.center_loss_weight * center_loss + self.offset_loss_weight * offset_loss
            self.log('train_center_loss', center_loss, on_step=False, on_epoch=True, prog_bar=False)
            self.log('train_offset_loss', offset_loss, on_step=False, on_epoch=True, prog_bar=False)

        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_acc', self.accuracy(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('train_precision', self.precision(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('train_recall', self.recall(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('train_f1', self.f1_score(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('train_iou', self.iou(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, masks, structure_masks, centers, offsets = self._unpack_batch(batch)
        outputs = self(images)

        structure_logits = pred_center = pred_offset = None
        if isinstance(outputs, tuple):
            if len(outputs) == 4:
                semantic_logits, structure_logits, pred_center, pred_offset = outputs
            elif len(outputs) == 3:
                semantic_logits, pred_center, pred_offset = outputs
            else:
                semantic_logits, structure_logits = outputs
        else:
            semantic_logits = outputs

        preds = torch.argmax(semantic_logits, dim=1)
        loss = self.criterion(semantic_logits, masks.squeeze(1).long())

        if structure_logits is not None and structure_masks is not None:
            struct_loss = self.structure_criterion(structure_logits, structure_masks.squeeze(1).long())
            loss = loss + self.structure_loss_weight * struct_loss
            struct_preds = torch.argmax(structure_logits, dim=1)
            self.log('val_struct_loss', struct_loss, on_step=False, on_epoch=True, prog_bar=False)
            self.log('val_struct_iou', self.structure_iou(struct_preds, structure_masks.squeeze(1)), on_epoch=True, prog_bar=False)
            self.log('val_struct_f1', self.structure_f1(struct_preds, structure_masks.squeeze(1)), on_epoch=True, prog_bar=False)

        if pred_center is not None and centers is not None:
            fg_mask = centers > 0.01
            center_loss = self._center_focal_loss(pred_center.squeeze(1), centers)
            offset_loss = self._offset_l1_loss(pred_offset, offsets, fg_mask)
            loss = loss + self.center_loss_weight * center_loss + self.offset_loss_weight * offset_loss
            self.log('val_center_loss', center_loss, on_step=False, on_epoch=True, prog_bar=False)
            self.log('val_offset_loss', offset_loss, on_step=False, on_epoch=True, prog_bar=False)

        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_acc', self.accuracy(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('val_precision', self.precision(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('val_recall', self.recall(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('val_f1', self.f1_score(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('val_iou', self.iou(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        images, masks, structure_masks, centers, offsets = self._unpack_batch(batch)
        outputs = self(images)

        structure_logits = pred_center = pred_offset = None
        if isinstance(outputs, tuple):
            if len(outputs) == 4:
                semantic_logits, structure_logits, pred_center, pred_offset = outputs
            elif len(outputs) == 3:
                semantic_logits, pred_center, pred_offset = outputs
            else:
                semantic_logits, structure_logits = outputs
        else:
            semantic_logits = outputs

        preds = torch.argmax(semantic_logits, dim=1)
        loss = self.criterion(semantic_logits, masks.squeeze(1).long())

        if structure_logits is not None and structure_masks is not None:
            struct_loss = self.structure_criterion(structure_logits, structure_masks.squeeze(1).long())
            loss = loss + self.structure_loss_weight * struct_loss
            struct_preds = torch.argmax(structure_logits, dim=1)
            self.log('test_struct_loss', struct_loss, on_step=False, on_epoch=True, prog_bar=False)
            self.log('test_struct_iou', self.structure_iou(struct_preds, structure_masks.squeeze(1)), on_epoch=True, prog_bar=False)
            self.log('test_struct_f1', self.structure_f1(struct_preds, structure_masks.squeeze(1)), on_epoch=True, prog_bar=False)

        if pred_center is not None and centers is not None:
            fg_mask = centers > 0.01
            center_loss = self._center_focal_loss(pred_center.squeeze(1), centers)
            offset_loss = self._offset_l1_loss(pred_offset, offsets, fg_mask)
            loss = loss + self.center_loss_weight * center_loss + self.offset_loss_weight * offset_loss
            self.log('test_center_loss', center_loss, on_step=False, on_epoch=True, prog_bar=False)
            self.log('test_offset_loss', offset_loss, on_step=False, on_epoch=True, prog_bar=False)

        self.log('test_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('test_acc', self.accuracy(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('test_precision', self.precision(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('test_recall', self.recall(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('test_f1', self.f1_score(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        self.log('test_iou', self.iou(preds, masks.squeeze(1)), on_epoch=True, prog_bar=True)
        return loss


    def configure_optimizers(self):
        if config_param.MODEL_VARIANT == "M1":
            return config_param.OPTIMIZER(
                self.parameters(), lr=config_param.LEARNING_RATE,
                betas=config_param.BETAS, weight_decay=config_param.WEIGHT_DECAY,
            )
        return config_param.OPTIMIZER(self.parameters(), lr=config_param.LEARNING_RATE)

    def train_dataloader(self):
        return utils.get_train_loader(self.image_folder, self.mask_folder, self.transform)

    def val_dataloader(self):
        return utils.get_val_loader(self.image_folder, self.mask_folder, self.transform)

    def test_dataloader(self):
        return utils.get_test_loader(self.image_folder, self.mask_folder, self.transform)
    # def train_dataloader(self):
    #     train_transform = get_transform(train=True, enable_augmentation=config_param.ENABLE_DATA_AUGMENTATION)
    #     print(f"🔧 Train transform created: {train_transform is not None}")
    #     return utils.get_train_loader(self.image_folder, self.mask_folder, train_transform)

    # def val_dataloader(self):
    #     val_transform = get_transform(train=False, enable_augmentation=False)
    #     print(f"🔧 Val transform created: {val_transform is not None}")
    #     return utils.get_val_loader(self.image_folder, self.mask_folder, val_transform)

    # def test_dataloader(self):
    #     test_transform = get_transform(train=False, enable_augmentation=False)
    #     print(f"🔧 Test transform created: {test_transform is not None}")
    #     return utils.get_test_loader(self.image_folder, self.mask_folder, test_transform)
    
 