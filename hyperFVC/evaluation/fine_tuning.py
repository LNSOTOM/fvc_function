"""Prepare a pretrained model for target-domain fine-tuning."""


def configure_fine_tuning(model, trainable_modules=None):
    """Select trainable parameters before constructing the optimizer.

    Pass module names from model.named_modules(), or None to train all weights.
    """
    modules = None
    if trainable_modules is not None:
        by_name = dict(model.named_modules())
        modules = [by_name[name] for name in trainable_modules]
        if not modules or not any(p.numel() for m in modules for p in m.parameters()):
            raise ValueError("Select at least one module with trainable parameters")
    model.requires_grad_(modules is None)
    if modules is not None:
        for module in modules:
            module.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
