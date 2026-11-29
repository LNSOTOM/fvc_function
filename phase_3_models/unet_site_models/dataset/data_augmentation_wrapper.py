import torch
import gc
from torch.utils.data import ConcatDataset
import os

import numpy as np
import torch
from dataset.image_preprocessing import load_raw_multispectral_image, prep_normalise_image, prep_contrast_stretch_image, convertImg_to_tensor, load_raw_rgb_image
from dataset.mask_preprocessing import prep_mask, prep_mask_preserve_nan, convertMask_to_tensor
from albumentations import Compose
from dataset.data_augmentation import get_train_augmentation, maybe_apply_class_aware_shadow_hard_negative

import numpy as np
import torch
from dataset.data_augmentation import get_train_augmentation

import torch
import gc
from torch.utils.data import ConcatDataset

import numpy as np
import torch
from dataset.image_preprocessing import load_raw_multispectral_image, prep_normalise_image, prep_contrast_stretch_image, convertImg_to_tensor, load_raw_rgb_image
from dataset.mask_preprocessing import prep_mask, prep_mask_preserve_nan, convertMask_to_tensor
from albumentations import Compose
from dataset.data_augmentation import get_train_augmentation


class AlbumentationsTorchWrapper:
    """
    Wrapper to apply Albumentations transforms to PyTorch tensors or NumPy arrays.
    Carefully handles NaN values in masks and preserves no-data regions.
    """
    def __init__(self, transform=None, debug=False):
        self.transform = transform if transform else get_train_augmentation()
        self.debug = debug  # Control debug output

    @staticmethod
    def _prepare_image_for_albumentations(image_np):
        if image_np.ndim != 3:
            raise ValueError(f"Expected image with 3 dims, got shape={image_np.shape}")

        # Detect CHW vs HWC conservatively. In this project images are expected to
        # be channels-first on input, but make the wrapper robust to either layout.
        if image_np.shape[0] < image_np.shape[1] and image_np.shape[0] < image_np.shape[2]:
            return np.transpose(image_np, (1, 2, 0)), "chw"
        if image_np.shape[2] < image_np.shape[0] and image_np.shape[2] < image_np.shape[1]:
            return image_np, "hwc"

        # Ambiguous case: default to channels-first because that is what the data
        # pipeline provides for multispectral/hyperspectral tiles.
        return np.transpose(image_np, (1, 2, 0)), "chw"

    @staticmethod
    def _restore_image_from_albumentations(image_np, original_layout):
        if original_layout == "chw" and image_np.ndim == 3:
            return np.transpose(image_np, (2, 0, 1))
        return image_np

    @staticmethod
    def _prepare_mask_for_albumentations(mask_np):
        if mask_np is None:
            return None
        if mask_np.ndim == 2:
            return mask_np
        if mask_np.ndim == 3 and mask_np.shape[0] == 1:
            return mask_np[0]
        if mask_np.ndim == 3 and mask_np.shape[2] == 1:
            return mask_np[:, :, 0]
        raise ValueError(f"Expected mask as [H,W] or singleton-channel mask, got shape={mask_np.shape}")

    def __call__(self, *args):
        """
        Apply albumentations transforms to inputs and preserve no-data (NaN) pixels in the mask.
        Uses the augmented image's zero-value pixels as the reference to set no-data regions in the mask.
        
        Args:
            args: Either (image_tensor, mask_tensor) or a tuple containing both.

        Returns:
            Tuple of transformed (image_tensor, mask_tensor)
        """
        # Unpack inputs - standardize to handle both cases
        if isinstance(args, tuple) and len(args) == 2:
            image_tensor, mask_tensor = args
        else:
            image_tensor, mask_tensor = args, None
        
        # Check input types and handle accordingly
        is_torch_input = isinstance(image_tensor, torch.Tensor)
        
        # Skip processing for very large arrays/tensors to avoid OOM
        if is_torch_input:
            if image_tensor.numel() > 5e7:  # Skip for tensors larger than ~50M elements
                return image_tensor, mask_tensor
        else:  # NumPy array
            if image_tensor.size > 5e7:  # Use .size for NumPy arrays
                return image_tensor, mask_tensor
            
        # Save original dtypes
        orig_img_dtype = image_tensor.dtype
        orig_mask_dtype = mask_tensor.dtype if mask_tensor is not None else None

        # Convert inputs to numpy arrays
        if torch.is_tensor(image_tensor):
            image_np = image_tensor.cpu().numpy() if image_tensor.is_cuda else image_tensor.numpy()
        else:
            image_np = np.array(image_tensor)
            
        if mask_tensor is not None:
            if torch.is_tensor(mask_tensor):
                mask_np = mask_tensor.cpu().numpy() if mask_tensor.is_cuda else mask_tensor.numpy()
            else:
                mask_np = np.array(mask_tensor)
            mask_np = self._prepare_mask_for_albumentations(mask_np)
        else:
            raise ValueError("AlbumentationsTorchWrapper requires both image and mask inputs.")
                
        # Ensure mask is float32 (so it can represent NaN)
        if not np.issubdtype(mask_np.dtype, np.floating):
            mask_np = mask_np.astype(np.float32)
            
        # Debug: Pre-transform info about NaNs
        num_nan_before = np.sum(np.isnan(mask_np))
        if self.debug and num_nan_before > 0:  # Only print if debug is enabled
            print(f"📊 PRE-AUG: mask shape={mask_np.shape}, dtype={mask_np.dtype}")
            print(f"  - Original NaN count: {num_nan_before}")
            print(f"  - Unique valid values: {np.unique(mask_np[~np.isnan(mask_np)])}")

        image_np, original_layout = self._prepare_image_for_albumentations(image_np)
        if image_np.shape[:2] != mask_np.shape[:2]:
            raise ValueError(
                "Image/mask spatial shape mismatch before augmentation: "
                f"image={image_np.shape}, mask={mask_np.shape}"
            )

        # Strict ignore tracking: capture the ignore positions of the source mask
        # (NaN or -1) and pass them through Albumentations as an extra mask so any
        # geometric transform applies the same flip/rotate to them. We then re-impose
        # NaN on those positions after the pipeline, guaranteeing -1/ignore pixels
        # never get reassigned to NPV/PV/BE by any transform or downstream logic.
        ignore_pre = ~np.isfinite(mask_np) | (mask_np == -1)
        ignore_mask_np = ignore_pre.astype(np.uint8)

        try:
            # Transform the image and mask. The ignore mask is passed as an
            # additional 'mask'-type target so it follows identical geometry.
            transformed = self.transform(
                image=image_np,
                mask=mask_np,
                ignore_mask=ignore_mask_np,
            ) if "ignore_mask" in getattr(self.transform, "additional_targets", {}) else self.transform(
                image=image_np,
                mask=mask_np,
            )
            aug_image_np = transformed['image']
            aug_mask_np = transformed['mask']
            aug_mask_np = self._prepare_mask_for_albumentations(np.array(aug_mask_np))

            aug_ignore_np = transformed.get('ignore_mask') if isinstance(transformed, dict) else None
            if aug_ignore_np is None:
                # Fall back: re-derive ignore from the augmented mask itself (NaN).
                aug_ignore_np = (~np.isfinite(aug_mask_np)).astype(np.uint8)
            else:
                aug_ignore_np = self._prepare_mask_for_albumentations(np.array(aug_ignore_np))
                aug_ignore_np = (aug_ignore_np > 0).astype(np.uint8)

            # Force NaN at all positions that were ignore in the source mask.
            if not np.issubdtype(aug_mask_np.dtype, np.floating):
                aug_mask_np = aug_mask_np.astype(np.float32)
            aug_mask_np[aug_ignore_np.astype(bool)] = np.nan

            aug_image_np = maybe_apply_class_aware_shadow_hard_negative(aug_image_np, aug_mask_np)

            # Convert image back to its original layout immediately.
            aug_image_np = self._restore_image_from_albumentations(np.array(aug_image_np), original_layout)

            # Re-impose ignore one more time after class-aware shadow remap, in
            # case any future transform mutates pixels near the ignore boundary.
            aug_mask_np[aug_ignore_np.astype(bool)] = np.nan

            aug_image_hw = aug_image_np.shape[1:] if aug_image_np.ndim == 3 and original_layout == "chw" else aug_image_np.shape[:2]
            if aug_image_hw != aug_mask_np.shape:
                raise ValueError(
                    "Image/mask spatial shape mismatch after augmentation: "
                    f"image={aug_image_np.shape}, mask={aug_mask_np.shape}"
                )
                
            # Optional heuristic:
            # Some geometric transforms (shift/affine/warp with constant fill) can create
            # artificial border pixels. Historically we inferred these via all-bands==0 in
            # the augmented image and forced the mask to no-data there.
            #
            # For MICA minimal augmentation (flips/rot90/gain), this heuristic is NOT
            # needed and can be wrong if valid pixels can be all-zero.
            infer_from_allzero = os.getenv("AUG_INFER_NODATA_FROM_ALLZERO", "0").strip().lower() in {"1", "true", "yes", "y", "on"}
            if infer_from_allzero:
                zero_pixels = np.all(aug_image_np == 0, axis=0)
                if np.any(zero_pixels):
                    from scipy import ndimage
                    edge_pixels = ndimage.binary_dilation(zero_pixels, iterations=1)
                    aug_mask_np[edge_pixels] = np.nan
            
            # Debug: Post-transform info about NaNs
            num_nan_after = np.sum(np.isnan(aug_mask_np))
            if self.debug and (num_nan_before > 0 or num_nan_after > 0):  # Only print if debug is enabled
                print(f"📊 POST-AUG: mask shape={aug_mask_np.shape}, dtype={aug_mask_np.dtype}")
                print(f"  - NaN count after aug: {num_nan_after}")
                print(f"  - Unique valid values: {np.unique(aug_mask_np[~np.isnan(aug_mask_np)])}")

        except Exception as e:
            if self.debug:  # Only print if debug is enabled
                print(f"❌ Augmentation failed: {e}")
                print("➡️ Using original data instead.")
            
            # Fallback to original data
            return image_tensor, mask_tensor

        # If input was a torch tensor, convert back to tensor with correct dtype
        if is_torch_input:
            # Convert NaNs to appropriate value for PyTorch tensors
            if np.isnan(aug_mask_np).any():
                # For training with torch loss functions, use -1 instead of NaN
                aug_mask_np = np.where(np.isnan(aug_mask_np), -1, aug_mask_np)
            
            # Convert to PyTorch tensor with appropriate dtype
            if str(orig_img_dtype) == 'float32':
                image_tensor = torch.from_numpy(np.ascontiguousarray(aug_image_np)).float()
            elif str(orig_img_dtype) == 'float64':
                image_tensor = torch.from_numpy(np.ascontiguousarray(aug_image_np)).double()
            elif str(orig_img_dtype) == 'int64':
                image_tensor = torch.from_numpy(np.ascontiguousarray(aug_image_np)).long()
            elif str(orig_img_dtype) == 'int32':
                image_tensor = torch.from_numpy(np.ascontiguousarray(aug_image_np)).int()
            else:
                image_tensor = torch.from_numpy(np.ascontiguousarray(aug_image_np))

            if mask_tensor is not None:
                if str(orig_mask_dtype) == 'float32':
                    mask_tensor = torch.from_numpy(np.ascontiguousarray(aug_mask_np)).float()
                elif str(orig_mask_dtype) == 'float64':
                    mask_tensor = torch.from_numpy(np.ascontiguousarray(aug_mask_np)).double()
                elif str(orig_mask_dtype) == 'int64':
                    mask_tensor = torch.from_numpy(np.ascontiguousarray(aug_mask_np)).long()
                elif str(orig_mask_dtype) == 'int32':
                    mask_tensor = torch.from_numpy(np.ascontiguousarray(aug_mask_np)).int()
                else:
                    mask_tensor = torch.from_numpy(np.ascontiguousarray(aug_mask_np))
        else:
            # Return NumPy arrays if input was NumPy
            image_tensor = aug_image_np
            mask_tensor = aug_mask_np

        # Clean up to help garbage collection
        del image_np, mask_np, aug_image_np, aug_mask_np
        
        return image_tensor, mask_tensor

# class AlbumentationsTorchWrapper:
#     """
#     Wrapper for Albumentations transforms to work with PyTorch tensors and preserve NaN values.
#     NaN mask pixels are reassigned using the augmented image’s zero regions.
#     """

#     def __init__(self, transform=None):
#         self.transform = transform if transform is not None else get_train_augmentation()

#     def __call__(self, image_tensor, mask_tensor):
#         # Ensure inputs are torch tensors and convert to numpy
#         if isinstance(image_tensor, torch.Tensor):
#             image_np = image_tensor.cpu().numpy()
#         elif isinstance(image_tensor, np.ndarray):
#             image_np = image_tensor
#         else:
#             raise TypeError(f"Unsupported image type: {type(image_tensor)}")

#         if isinstance(mask_tensor, torch.Tensor):
#             mask_np = mask_tensor.cpu().numpy()
#         elif isinstance(mask_tensor, np.ndarray):
#             mask_np = mask_tensor
#         else:
#             raise TypeError(f"Unsupported mask type: {type(mask_tensor)}")

#         # Ensure float32 for NaN support
#         if not np.issubdtype(mask_np.dtype, np.floating):
#             mask_np = mask_np.astype(np.float32)

#         try:
#             # Apply Albumentations transform
#             transformed = self.transform(
#                 image=image_np.transpose(1, 2, 0),  # CHW -> HWC
#                 mask=mask_np
#             )
#             aug_image_np = transformed['image'].transpose(2, 0, 1)  # HWC -> CHW
#             aug_mask_np = transformed['mask']

#             # Identify NaN areas using zero-valued pixels in the image
#             nan_mask = np.all(aug_image_np == 0, axis=0)
#             aug_mask_np[nan_mask] = np.nan

#             # Ensure float32 for NaNs
#             if not np.issubdtype(aug_mask_np.dtype, np.floating):
#                 aug_mask_np = aug_mask_np.astype(np.float32)

#             # Convert back to tensors
#             aug_image_tensor = torch.from_numpy(aug_image_np).float()
#             aug_mask_tensor = torch.from_numpy(aug_mask_np).float()  # Still float, will be cast to long later

#             return aug_image_tensor, aug_mask_tensor

#         except Exception as e:
#             print(f"❌ Albumentations augmentation failed: {e}")
#             # Fallback to original inputs
#             image_tensor = torch.from_numpy(image_np).float() if isinstance(image_tensor, np.ndarray) else image_tensor
#             mask_tensor = torch.from_numpy(mask_np).float() if isinstance(mask_tensor, np.ndarray) else mask_tensor
#             return image_tensor, mask_tensor

    

class MemoryEfficientAugmentation(torch.utils.data.Dataset):
    """Memory-efficient augmentation that doesn't duplicate the dataset in memory.
    
    This implementation:
    1. Creates virtual augmented samples without storing them in memory
    2. Maintains original indices information for spatial cross-validation
    3. Supports configurable augmentation ratio
    4. Preserves all attributes from the original dataset
    """
    def __init__(self, base_dataset, indices=None, augmentation_ratio=1.0):
        self.dataset = base_dataset
        self.indices = indices if indices is not None else list(range(len(base_dataset)))
        self.augmentation_ratio = augmentation_ratio
        
        # Calculate effective length based on original dataset and augmentation ratio
        self.effective_len = int(len(self.indices) * (1 + augmentation_ratio))
        
        # Store original indices for reference in water distribution
        self.original_indices = self.indices.copy() if hasattr(self.indices, 'copy') else self.indices
    
    def __len__(self):
        return self.effective_len
    
    def __getitem__(self, idx):
        # If idx is beyond original dataset length, it's an augmented sample
        is_augmented = idx >= len(self.indices)
        
        # Get the actual index in the original dataset
        real_idx = idx % len(self.indices)
        original_idx = self.indices[real_idx]
        
        # Get the original sample
        image, mask = self.dataset[original_idx]
        
        # Apply augmentation only to augmented indices
        if is_augmented:
            image, mask = apply_combined_augmentations(image, mask)
            
        return image, mask
        
    def __getattr__(self, name):
        # Pass through any attributes not found to the underlying dataset
        if hasattr(self.dataset, name):
            return getattr(self.dataset, name)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def get_original_sample(self, idx):
        """Get the original sample without augmentation, useful for debugging."""
        if idx >= len(self.indices):
            real_idx = idx % len(self.indices)
            original_idx = self.indices[real_idx]
            return self.dataset[original_idx]
        return self.dataset[self.indices[idx]]

# Keep this class for backward compatibility
class AugmentationWrapper(MemoryEfficientAugmentation):
    """Legacy wrapper for backward compatibility."""
    def __init__(self, dataset):
        super().__init__(dataset, indices=None, augmentation_ratio=1.0)

# Enhanced version of IndexedConcatDataset with memory management
class IndexedConcatDataset(ConcatDataset):
    """ConcatDataset that preserves dataset indices information with memory optimization."""
    def __init__(self, datasets, indices=None, original_indices=None):
        super().__init__(datasets)
        self.indices = indices
        self.original_indices = original_indices
        
    def __getitem__(self, idx):
        # Get the item using parent implementation
        result = super().__getitem__(idx)
        
        # Explicitly release any intermediate variables to help garbage collection
        if idx % 50 == 0:  # Periodically trigger GC to prevent memory buildup
            gc.collect()
            
        return result
    
from torch.utils.data import Subset

class TransformSubset(Subset):
    def __init__(self, dataset, indices, transform=None):
        super().__init__(dataset, indices)
        self.transform = transform
        self.original_indices = list(indices)
    
    def __getitem__(self, idx):
        image, mask = self.dataset[self.indices[idx]]
        
        # Add debug print statement
        if self.transform:
            print(f"TransformSubset applying transform to item {idx}")
            image, mask = self.transform((image, mask))
            
        return image, mask
    
from torch.utils.data import Dataset, Subset

class SubsetWithTransform(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        sample = self.subset[index]
        if self.transform:
            # Always pass as a tuple to ensure consistency
            if isinstance(sample, tuple) and len(sample) == 2:
                image, mask = sample
                # Pass as a single tuple argument
                return self.transform((image, mask))
            else:
                return self.transform(sample)
        return sample

    def __len__(self):
        return len(self.subset)