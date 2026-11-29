import os
import time
import torch
import gc
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR

# Utility function to print GPU memory usage
# def print_gpu_memory_usage(stage="", reset_peak=False):
#     """Enhanced memory tracking with option to reset peak memory usage."""
#     if torch.cuda.is_available():
#         allocated = torch.cuda.memory_allocated() / (1024 ** 3)
#         reserved = torch.cuda.memory_reserved() / (1024 ** 3)
#         max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
        
#         print(f"{stage} - GPU Memory: "
#               f"Current={allocated:.2f}GB, "
#               f"Reserved={reserved:.2f}GB, "
#               f"Peak={max_allocated:.2f}GB")
        
#         # Reset peak memory stats if requested
#         if reset_peak:
#             torch.cuda.reset_peak_memory_stats()
            
#     # CPU memory
#     process = psutil.Process(os.getpid())
#     ram_usage = process.memory_info().rss / (1024 ** 3)
#     print(f"{stage} - RAM Usage: {ram_usage:.2f}GB")


# Utility function to print GPU memory usage - original version
def print_gpu_memory_usage(stage=""):
    allocated = torch.cuda.memory_allocated() / (1024 ** 3)  # Convert bytes to GB
    cached = torch.cuda.memory_reserved() / (1024 ** 3)  # Convert bytes to GB
    print(f"{stage} - Allocated memory: {allocated:.2f} GB, Cached memory: {cached:.2f} GB")


def _valid_pixel_count(masks, ignore_index=-1):
    return int((masks != ignore_index).sum().item())


_FORCE_PYTHON_GC = os.getenv("FORCE_PYTHON_GC", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
    "on",
}


def _maybe_run_gc():
    if _FORCE_PYTHON_GC:
        gc.collect()


def _summarize_non_finite_values(tensor):
    return {
        "nan": int(torch.isnan(tensor).sum().item()),
        "posinf": int(torch.isposinf(tensor).sum().item()),
        "neginf": int(torch.isneginf(tensor).sum().item()),
    }


def _sanitize_image_batch(images):
    stats = _summarize_non_finite_values(images)
    if not any(stats.values()):
        return images, None
    sanitized = torch.nan_to_num(images, nan=0.0, posinf=0.0, neginf=0.0)
    return sanitized, stats


def _snapshot_normalization_buffers(model):
    snapshot = []
    for module in model.modules():
        module_state = {}
        for name in ("running_mean", "running_var", "num_batches_tracked"):
            value = getattr(module, name, None)
            if isinstance(value, torch.Tensor):
                module_state[name] = value.detach().clone()
        if module_state:
            snapshot.append((module, module_state))
    return snapshot


def _restore_normalization_buffers(snapshot):
    for module, module_state in snapshot:
        for name, value in module_state.items():
            current = getattr(module, name, None)
            if isinstance(current, torch.Tensor):
                current.copy_(value)


def _repair_non_finite_normalization_buffers(model):
    repaired = 0
    for module in model.modules():
        running_mean = getattr(module, "running_mean", None)
        if isinstance(running_mean, torch.Tensor) and not torch.isfinite(running_mean).all():
            running_mean.copy_(torch.nan_to_num(running_mean, nan=0.0, posinf=0.0, neginf=0.0))
            repaired += 1

        running_var = getattr(module, "running_var", None)
        if isinstance(running_var, torch.Tensor) and not torch.isfinite(running_var).all():
            repaired_var = torch.nan_to_num(running_var, nan=1.0, posinf=1.0, neginf=1.0)
            running_var.copy_(torch.clamp(repaired_var, min=1e-6))
            repaired += 1

        num_batches_tracked = getattr(module, "num_batches_tracked", None)
        if isinstance(num_batches_tracked, torch.Tensor) and not torch.isfinite(num_batches_tracked.float()).all():
            num_batches_tracked.zero_()
            repaired += 1

    return repaired


def _compute_multihead_loss(outputs, batch_extras, criterion):
    """Compute combined loss across all active heads.

    Parameters
    ----------
    outputs : tensor or tuple
        Raw model output.  A tuple of (sem, struct, center, offset) or
        (sem, center, offset) or (sem, struct) or just sem.
    batch_extras : tuple
        Extra tensors from the batch beyond (images, fvc_masks):
        may be (struct_masks,), (center, offset), or (struct_masks, center, offset).
    criterion : callable
        FVC focal-loss criterion.

    Returns
    -------
    sem_logits : tensor   — semantic logits (for isfinite check)
    loss       : tensor   — combined scalar loss
    """
    import config_param as _cp
    import torch.nn.functional as F

    # ── unpack model outputs ──────────────────────────────────────────────────
    if isinstance(outputs, tuple):
        if len(outputs) == 4:
            sem_logits, struct_logits, pred_center, pred_offset = outputs
        elif len(outputs) == 3:
            sem_logits, pred_center, pred_offset = outputs
            struct_logits = None
        elif len(outputs) == 2:
            sem_logits, struct_logits = outputs
            pred_center = pred_offset = None
        else:
            sem_logits = outputs[0]
            struct_logits = pred_center = pred_offset = None
    else:
        sem_logits = outputs
        struct_logits = pred_center = pred_offset = None

    # ── unpack extra batch tensors ────────────────────────────────────────────
    struct_masks = center_targets = offset_targets = None
    if len(batch_extras) == 3:
        struct_masks, center_targets, offset_targets = batch_extras
    elif len(batch_extras) == 2:
        center_targets, offset_targets = batch_extras
    elif len(batch_extras) == 1:
        struct_masks = batch_extras[0]

    # ── FVC semantic loss ─────────────────────────────────────────────────────
    # batch_extras[0] is fvc_masks, already extracted by caller as `masks`
    # criterion expects (sem_logits, fvc_masks) — handled by the caller

    # ── structure head loss ───────────────────────────────────────────────────
    struct_loss = torch.tensor(0.0, device=sem_logits.device)
    if struct_logits is not None and struct_masks is not None:
        struct_masks_dev = struct_masks.to(sem_logits.device)
        n_struct = getattr(_cp, 'STRUCTURE_CLASSES', 5)
        _raw_weights = getattr(_cp, 'STRUCTURE_CLASS_WEIGHTS', None)
        if _raw_weights is not None:
            _w = torch.tensor(_raw_weights, dtype=torch.float32, device=sem_logits.device)
        else:
            _w = None
        struct_loss = F.cross_entropy(struct_logits, struct_masks_dev.long(), ignore_index=-1,
                                      weight=_w, reduction='mean')

    # ── instance head loss (center heatmap + offset map) ─────────────────────
    center_loss = torch.tensor(0.0, device=sem_logits.device)
    offset_loss = torch.tensor(0.0, device=sem_logits.device)
    if pred_center is not None and center_targets is not None:
        ct = center_targets.to(sem_logits.device)
        if pred_center.shape != ct.shape:
            # pred_center may have an extra channel dim from the model head
            if pred_center.dim() == ct.dim() + 1:
                pred_center = pred_center.squeeze(1)
        center_loss = F.mse_loss(pred_center, ct, reduction='mean')
    if pred_offset is not None and offset_targets is not None:
        ot = offset_targets.to(sem_logits.device)
        offset_loss = F.l1_loss(pred_offset, ot, reduction='mean')

    return (sem_logits, struct_loss, center_loss, offset_loss)


def _forward_and_loss_with_precision_fallback(model, criterion, images, masks, amp_enabled, accumulation_steps, training, batch_extras=()):
    import config_param as _cp
    used_fp32_fallback = False

    def _compute_loss(outputs):
        sem_logits, struct_loss, center_loss, offset_loss = _compute_multihead_loss(outputs, batch_extras, criterion)
        fvc_loss = criterion(sem_logits, masks)
        w_struct  = getattr(_cp, 'STRUCTURE_LOSS_WEIGHT', 0.5)
        w_center  = getattr(_cp, 'INSTANCE_CENTER_LOSS_WEIGHT', 200.0)
        w_offset  = getattr(_cp, 'INSTANCE_OFFSET_LOSS_WEIGHT', 0.01)
        total = fvc_loss + w_struct * struct_loss + w_center * center_loss + w_offset * offset_loss
        return sem_logits, total / accumulation_steps

    if amp_enabled:
        buffer_snapshot = _snapshot_normalization_buffers(model) if training else None
        with autocast(enabled=True):
            outputs = model(images)
            sem_logits, loss = _compute_loss(outputs)
            if torch.isfinite(sem_logits).all():
                return sem_logits, loss, used_fp32_fallback

        if buffer_snapshot is not None:
            _restore_normalization_buffers(buffer_snapshot)

        with autocast(enabled=False):
            outputs = model(images)
            sem_logits, loss = _compute_loss(outputs)
        used_fp32_fallback = True
        return sem_logits, loss, used_fp32_fallback

    outputs = model(images)
    sem_logits, loss = _compute_loss(outputs)
    return sem_logits, loss, used_fp32_fallback


_USE_AMP = os.getenv("USE_AMP", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
    "on",
}
_AMP_INIT_SCALE = float(os.getenv("AMP_INIT_SCALE", "1024").strip())
_AMP_GROWTH_INTERVAL = int(os.getenv("AMP_GROWTH_INTERVAL", "2000").strip())
_USE_ONE_CYCLE = os.getenv("USE_ONE_CYCLE", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
    "on",
}
_ONE_CYCLE_MAX_LR_RAW = os.getenv("ONE_CYCLE_MAX_LR")


def _resolve_one_cycle_max_lr(optimizer):
    if _ONE_CYCLE_MAX_LR_RAW and _ONE_CYCLE_MAX_LR_RAW.strip():
        raw = _ONE_CYCLE_MAX_LR_RAW.strip()
        if raw.lower() in {"optimizer", "param_group", "param_groups", "group_lrs"}:
            group_lrs = [float(group["lr"]) for group in optimizer.param_groups]
            return group_lrs if len(group_lrs) > 1 else group_lrs[0]
        if "," in raw:
            return [float(value.strip()) for value in raw.split(",") if value.strip()]
        return float(raw)

    group_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    return group_lrs if len(group_lrs) > 1 else group_lrs[0]


def _reduce_scaler_scale(scaler):
    current_scale = float(scaler.get_scale())
    new_scale = max(current_scale / 2.0, 1.0)
    scaler.update(new_scale=new_scale)
    return current_scale, new_scale
    
# Utility function to print GPU memory usage
# def print_gpu_memory_usage(stage=""):
#     allocated = torch.cuda.memory_allocated() / (1024 ** 3)
#     reserved = torch.cuda.memory_reserved() / (1024 ** 3)
#     max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
#     print(f"{stage} - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB, Peak: {max_allocated:.2f} GB")
#     torch.cuda.reset_peak_memory_stats()
    

def run_training_loop(model, train_loader, val_loader, optimizer, criterion, max_epochs, block_idx, output_dir, device='cpu', logger=None, accumulation_steps=2):
    train_losses_per_epoch = []
    val_losses_per_epoch = []
    best_val_loss = float('inf')
    best_model_path = None
    
    os.makedirs(output_dir, exist_ok=True)

    if logger:
        writer = SummaryWriter(log_dir=logger.log_dir)
    else:
        writer = SummaryWriter()

    # Move model to device FIRST, then wrap with DataParallel
    model.to(device)
    
    # Use DataParallel for multi-GPU if available
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for training")
        model = torch.nn.DataParallel(model)
    amp_enabled = _USE_AMP and device != 'cpu' and torch.cuda.is_available()
    scaler = GradScaler(enabled=amp_enabled, init_scale=_AMP_INIT_SCALE, growth_interval=_AMP_GROWTH_INTERVAL)
    if amp_enabled:
        print(
            f"AMP enabled (init_scale={_AMP_INIT_SCALE:g}, growth_interval={_AMP_GROWTH_INTERVAL})"
        )
    else:
        print("AMP disabled")
    if len(train_loader) <= 0:
        raise ValueError(
            "Training loader is empty. Reduce BATCH_SIZE or disable drop_last for small folds."
        )
    scheduler = None
    if _USE_ONE_CYCLE:
        one_cycle_max_lr = _resolve_one_cycle_max_lr(optimizer)
        scheduler = OneCycleLR(
            optimizer,
            max_lr=one_cycle_max_lr,
            steps_per_epoch=len(train_loader),
            epochs=max_epochs,
        )
        print(f"Scheduler: OneCycleLR enabled (max_lr={one_cycle_max_lr})")
    else:
        print("Scheduler: disabled")

    total_start_time = time.time()

    for epoch in range(max_epochs):
        start_time = time.time()
        model.train()
        train_loss_sum = 0.0
        num_batches = 0
        skipped_train_batches = 0

        repaired_buffers = _repair_non_finite_normalization_buffers(model)
        if repaired_buffers:
            print(
                f"Repaired {repaired_buffers} non-finite normalization buffers before epoch {epoch+1}."
            )

        optimizer.zero_grad(set_to_none=True)
        print_gpu_memory_usage(f"Start of Epoch {epoch+1}")
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch[0].to(device=device, dtype=torch.float32)
            masks  = batch[1].to(device)
            # extra tensors: struct_masks, center_targets, offset_targets (optional)
            batch_extras = tuple(t.to(device) for t in batch[2:])

            images, image_stats = _sanitize_image_batch(images)
            if image_stats is not None:
                print(
                    f"Sanitized train batch at epoch {epoch+1}, step {batch_idx+1}: "
                    f"image tensor had non-finite values {image_stats}."
                )

            outputs, loss, used_fp32_fallback = _forward_and_loss_with_precision_fallback(
                model=model,
                criterion=criterion,
                images=images,
                masks=masks,
                amp_enabled=amp_enabled,
                accumulation_steps=accumulation_steps,
                training=True,
                batch_extras=batch_extras,
            )

            if used_fp32_fallback:
                print(
                    f"Retried train batch at epoch {epoch+1}, step {batch_idx+1} in float32 after AMP produced non-finite outputs."
                )

            if not torch.isfinite(outputs).all():
                skipped_train_batches += 1
                print(
                    f"Skipping train batch at epoch {epoch+1}, step {batch_idx+1}: "
                    f"model outputs contain non-finite values even after precision fallback. "
                    f"Valid pixels={_valid_pixel_count(masks)}"
                )
                optimizer.zero_grad(set_to_none=True)
                del images, masks, outputs, loss, batch_extras
                _maybe_run_gc()
                continue

            if not torch.isfinite(loss):
                skipped_train_batches += 1
                print(
                    f"Skipping train batch at epoch {epoch+1}, step {batch_idx+1}: "
                    f"loss is non-finite. Valid pixels={_valid_pixel_count(masks)}"
                )
                optimizer.zero_grad(set_to_none=True)
                del images, masks, outputs, loss, batch_extras
                _maybe_run_gc()
                continue

            scaler.scale(loss).backward()

            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1 == len(train_loader)):
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not torch.isfinite(grad_norm):
                    skipped_train_batches += 1
                    if amp_enabled:
                        old_scale, new_scale = _reduce_scaler_scale(scaler)
                        print(
                            f"Skipping optimizer step at epoch {epoch+1}, step {batch_idx+1}: "
                            f"gradient norm is non-finite ({grad_norm}). "
                            f"Reducing AMP scale from {old_scale:g} to {new_scale:g}."
                        )
                    else:
                        print(
                            f"Skipping optimizer step at epoch {epoch+1}, step {batch_idx+1}: "
                            f"gradient norm is non-finite ({grad_norm})."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    del grad_norm
                    continue
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                del grad_norm

            train_loss_sum += loss.item() * accumulation_steps
            num_batches += 1

            if (batch_idx + 1) % 10 == 0:
                print(f'Epoch {epoch+1}, Iteration {batch_idx+1} - Loss: {loss.item():.4f}')
                print_gpu_memory_usage(f"Training - Epoch {epoch+1}, Step {batch_idx+1}")
            
            torch.cuda.empty_cache()
            del images, masks, outputs, loss, batch_extras
            _maybe_run_gc()

        avg_train_loss = train_loss_sum / num_batches if num_batches > 0 else float('nan')
        train_losses_per_epoch.append(avg_train_loss)

        # Validation phase
        model.eval()
        val_loss_sum = 0.0
        num_val_batches = 0
        skipped_val_batches = 0

        with torch.no_grad():
            repaired_buffers = _repair_non_finite_normalization_buffers(model)
            if repaired_buffers:
                print(
                    f"Repaired {repaired_buffers} non-finite normalization buffers before validation at epoch {epoch+1}."
                )
            for batch in val_loader:
                images = batch[0].to(device=device, dtype=torch.float32)
                masks  = batch[1].to(device)
                batch_extras = tuple(t.to(device) for t in batch[2:])

                images, image_stats = _sanitize_image_batch(images)
                if image_stats is not None:
                    print(
                        f"Sanitized validation batch at epoch {epoch+1}: "
                        f"image tensor had non-finite values {image_stats}."
                    )

                outputs, loss, used_fp32_fallback = _forward_and_loss_with_precision_fallback(
                    model=model,
                    criterion=criterion,
                    images=images,
                    masks=masks,
                    amp_enabled=amp_enabled,
                    accumulation_steps=1,
                    training=False,
                    batch_extras=batch_extras,
                )
                if used_fp32_fallback:
                    print(
                        f"Retried validation batch at epoch {epoch+1} in float32 after AMP produced non-finite outputs."
                    )
                if not torch.isfinite(outputs).all():
                    skipped_val_batches += 1
                    print(
                        f"Skipping validation batch at epoch {epoch+1}: model outputs contain non-finite values even after precision fallback. "
                        f"Valid pixels={_valid_pixel_count(masks)}"
                    )
                    del images, masks, outputs, loss, batch_extras
                    _maybe_run_gc()
                    continue
                if not torch.isfinite(loss):
                    skipped_val_batches += 1
                    print(
                        f"Skipping validation batch at epoch {epoch+1}: loss is non-finite. "
                        f"Valid pixels={_valid_pixel_count(masks)}"
                    )
                    del images, masks, outputs, loss, batch_extras
                    _maybe_run_gc()
                    continue
                val_loss_sum += loss.item()
                num_val_batches += 1
                
                torch.cuda.empty_cache()
                del images, masks, outputs, loss, batch_extras
                _maybe_run_gc()

        avg_val_loss = val_loss_sum / num_val_batches if num_val_batches > 0 else float('nan')
        val_losses_per_epoch.append(avg_val_loss)

        # Logging to TensorBoard
        if logger:
            logger.log_metrics({'train_loss': avg_train_loss, 'val_loss': avg_val_loss}, epoch)

        print(f"Epoch [{epoch+1}/{max_epochs}] - Average Train Loss: {avg_train_loss:.4f}, Average Val Loss: {avg_val_loss:.4f}")
        if skipped_train_batches or skipped_val_batches:
            print(
                f"Epoch {epoch+1} skipped batches - train: {skipped_train_batches}, "
                f"val: {skipped_val_batches}"
            )
        writer.add_scalar('Loss/Train', avg_train_loss, epoch)
        writer.add_scalar('Loss/Val', avg_val_loss, epoch)
        
        print_gpu_memory_usage(f"End of Epoch {epoch+1}")
        _maybe_run_gc()
        torch.cuda.empty_cache()

        # Save model only every 10 epochs OR if it's the best model
        if (epoch + 1) % 10 == 0 or (torch.isfinite(torch.tensor(avg_val_loss)) and avg_val_loss < best_val_loss):
            epoch_model_path = os.path.join(output_dir, f'block_{block_idx + 1}_epoch_{epoch + 1}.pth')
            # Save the underlying model if using DataParallel
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save(model_to_save.state_dict(), epoch_model_path)
            print(f"Model saved at {epoch_model_path}")
            
            # Update the best model if current validation loss is the lowest
            if torch.isfinite(torch.tensor(avg_val_loss)) and avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_path = epoch_model_path
                print(f"✓ New best model! Val loss: {best_val_loss:.4f}")

    total_duration = time.time() - total_start_time
    print(f"Total training time for block {block_idx + 1}: {total_duration:.2f} seconds")

    # Plotting loss curves
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_epochs + 1), train_losses_per_epoch, color='#fc3468', label='Average Train Loss')
    plt.plot(range(1, max_epochs + 1), val_losses_per_epoch, color='blue', label='Average Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.title(f'Epoch vs. Average Loss - Block {block_idx + 1}')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f'block_{block_idx + 1}_training_validation_loss_plot.png'))
    # plt.show()
    plt.close()
    print(f"Plot saved")

    writer.close()
    
    print(f"Best model saved at {best_model_path} with validation loss: {best_val_loss:.4f}")
    return train_losses_per_epoch, val_losses_per_epoch, best_model_path, best_val_loss