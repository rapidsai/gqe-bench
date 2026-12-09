# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Questions answered from a serialized physical plan."""

from __future__ import annotations

from functools import lru_cache

from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import Message

from gqe_bench.physical_plan import proto


@lru_cache(maxsize=None)
def count_bloom_filters(plan: bytes) -> int:
    """Number of Bloom filter relations in a serialized ``PhysicalRelation``.

    A relation the plan shares is serialized once and referenced after that,
    so each filter counts once however many consumers it has.
    """
    return _count(proto.physical_plan.PhysicalRelation.FromString(plan), _is_bloom_filter)


@lru_cache(maxsize=None)
def count_session_sized_bloom_filters(plan: bytes) -> int:
    """Number of Bloom filter relations in a serialized ``PhysicalRelation`` that set no size.

    Those take the session's ``join_bloom_filter_bytes``. A relation with its own
    ``filter_bytes`` ignores it.
    """
    return _count(
        proto.physical_plan.PhysicalRelation.FromString(plan), _is_session_sized_bloom_filter
    )


def _is_bloom_filter(relation: Message) -> bool:
    return relation.HasField("bloom_filter")


def _is_session_sized_bloom_filter(relation: Message) -> bool:
    return _is_bloom_filter(relation) and not relation.bloom_filter.HasField("filter_bytes")


def _is_repeated(field: FieldDescriptor) -> bool:
    # Newer protobuf runtimes drop `label` in favor of `is_repeated`.
    if hasattr(field, "is_repeated"):
        return field.is_repeated
    return field.label == field.LABEL_REPEATED


def _count(message: Message, matches) -> int:
    count = 0
    if isinstance(message, proto.physical_plan.PhysicalRelation) and matches(message):
        count += 1
    for field, value in message.ListFields():
        if field.message_type is None:
            continue
        if field.message_type.GetOptions().map_entry:
            if field.message_type.fields_by_name["value"].message_type is None:
                continue
            children = value.values()
        elif _is_repeated(field):
            children = value
        else:
            children = (value,)
        count += sum(_count(child, matches) for child in children)
    return count
