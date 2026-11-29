"""Hold out complete spatial blocks during evaluation."""

from collections.abc import Hashable, Iterable, Sequence


def split_by_block(
    blocks: Sequence[Hashable], held_out: Iterable[Hashable]
) -> tuple[list[int], list[int]]:
    """Return training and evaluation indices from preassigned block IDs."""
    held_out = set(held_out)
    unknown = held_out.difference(blocks)
    if unknown:
        raise ValueError(f"Unknown held-out blocks: {unknown}")
    train, test = [], []
    for index, block in enumerate(blocks):
        partition = test if block in held_out else train
        partition.append(index)
    if not train or not test:
        raise ValueError("Both training and evaluation partitions need at least one tile")
    return train, test
