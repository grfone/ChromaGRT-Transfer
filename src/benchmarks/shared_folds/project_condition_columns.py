"""Unify two datasets' condition vocabularies.

ChromaGRT's condition vector is the table's condition columns, taken in order
from the first ``column.usp.code_*`` column to the end of the table. Its width
and its order are therefore properties of the dataset, not of the model, and
two datasets built from the same metadata schema do not necessarily share
them: the RP subset of RepoRT uses six USP column codes and the HILIC subset
uses four different ones.

A checkpoint trained on one of them carries its condition encoder's weights
positionally, so it can only be loaded into a run on the other if both present
the same condition columns in the same order. This module produces that common
vocabulary as the UNION of the two: a condition the reference does not know is
kept, at the end of the block, and a condition the target does not have becomes
a zero column.

The union is ordered reference-first and the target's extra columns are
appended, never inserted, because inserting would shift the positions the
pretrained weights are copied into. ``widen_condition_encoder`` in
``src.training.model_backends.chromagrt_pretrained`` relies on exactly that.
"""

from __future__ import annotations

import pandas as pd

CONDITION_BLOCK_PREFIX = "column.usp.code_"


def condition_columns(df: pd.DataFrame) -> list[str]:
    """Return the condition columns of a curated dataset, in order.

    The condition block starts at the first ``column.usp.code_*`` column and
    runs to the end of the table.
    """
    for index, column in enumerate(df.columns):
        if column.startswith(CONDITION_BLOCK_PREFIX):
            return list(df.columns[index:])
    raise ValueError(f"No condition columns found in table with columns {list(df.columns)[:10]}")


def project_condition_columns(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` in the union of the two condition vocabularies.

    The reference's condition columns come first, in the reference's order and
    at their original positions. Condition columns the target does not have are
    added as zeros; condition columns the target has that the reference lacks
    are appended after the reference block, so the target's own information is
    kept instead of discarded. The leading, non-condition columns are kept as
    they are.
    """
    reference_columns = condition_columns(reference)
    target_columns = condition_columns(df)
    target_column_set = set(target_columns)
    reference_column_set = set(reference_columns)
    leading = [column for column in df.columns if column not in target_column_set]
    projected = df[leading].copy()
    for column in reference_columns:
        if column in target_column_set:
            projected[column] = df[column]
        else:
            projected[column] = 0
    # Appended rather than inserted: the pretrained condition columns must keep
    # their indices for the checkpoint's weights to land on the right features.
    for column in target_columns:
        if column not in reference_column_set:
            projected[column] = df[column]
    return projected
