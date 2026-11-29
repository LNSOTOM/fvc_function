"""Build PyTorch loaders for a spatial fold without splitting parent tiles."""

from collections.abc import Hashable, Iterable, Sequence

from torch.utils.data import DataLoader, Dataset, Subset

from .spatial_blocks import split_by_block


def build_fold_loaders(
    dataset: Dataset,
    tile_ids: Sequence[Hashable],
    *,
    validation_tiles: Iterable[Hashable],
    test_tiles: Iterable[Hashable],
    batch_size: int,
    num_workers: int = 0,
    train_dataset: Dataset | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return training, validation and held-out test loaders for one recorded fold.

    Supply one parent tile ID per dataset item, in dataset order. Every patch
    from a tile is assigned to the same partition. An optional training dataset
    can apply augmentation on access and must have the same items in the same
    order as the unaugmented dataset used for validation and testing.
    """
    if len(tile_ids) != len(dataset):
        raise ValueError("Supply one parent tile ID per dataset item")
    if train_dataset is not None and len(train_dataset) != len(dataset):
        raise ValueError("The training dataset must match the unaugmented dataset length")

    validation_tiles = set(validation_tiles)
    test_tiles = set(test_tiles)
    if not validation_tiles or not test_tiles:
        raise ValueError("Supply validation and test tile IDs for the fold")
    if validation_tiles & test_tiles:
        raise ValueError("Validation and test tile IDs must be disjoint")
    unknown = (validation_tiles | test_tiles).difference(tile_ids)
    if unknown:
        raise ValueError(f"Unknown validation or test tile IDs: {unknown}")

    blocks = ["test" if tile in test_tiles else "development" for tile in tile_ids]
    development, test_indices = split_by_block(blocks, held_out={"test"})
    train_indices, validation_indices = [], []
    for index in development:
        partition = validation_indices if tile_ids[index] in validation_tiles else train_indices
        partition.append(index)
    if not train_indices or not validation_indices:
        raise ValueError("Each fold needs training and validation tiles")

    return build_partition_loaders(
        Subset(dataset if train_dataset is None else train_dataset, train_indices),
        Subset(dataset, validation_indices),
        Subset(dataset, test_indices),
        batch_size=batch_size,
        train_workers=num_workers,
        eval_workers=num_workers,
    )


def build_partition_loaders(
    train: Dataset,
    validation: Dataset,
    test: Dataset,
    *,
    batch_size: int,
    train_workers: int = 0,
    eval_workers: int = 0,
    pin_memory: bool = False,
    persistent_train_workers: bool = False,
    drop_last_train: bool = False,
    multiprocessing_context: str | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build loaders for datasets that the caller has already partitioned."""
    shared = {"batch_size": batch_size, "pin_memory": pin_memory}
    training_loader = DataLoader(
        train,
        **shared,
        shuffle=True,
        num_workers=train_workers,
        persistent_workers=train_workers > 0 and persistent_train_workers,
        drop_last=drop_last_train,
        multiprocessing_context=multiprocessing_context if train_workers > 0 else None,
    )
    evaluation = {
        **shared,
        "shuffle": False,
        "num_workers": eval_workers,
        "multiprocessing_context": multiprocessing_context if eval_workers > 0 else None,
    }
    return training_loader, DataLoader(validation, **evaluation), DataLoader(test, **evaluation)
