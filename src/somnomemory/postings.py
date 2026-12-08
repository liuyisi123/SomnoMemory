"""Segment-tree posting construction for bounded temporal and state queries."""
from __future__ import annotations
import torch
from torch import Tensor
STAGE_OPTIONS = ("W", "N1", "N2", "N3", "REM", "UNKNOWN")

class PostingBuilder:
    def __init__(self, width):
        self.event_range_top_k = width

    @staticmethod
    def _range_leaf_count(n_epochs: int) -> int:
            """Return the power-of-two leaf count of the immutable night index."""

            return 1 << max(0, int(n_epochs - 1)).bit_length()

    @staticmethod
    def _range_node_cover(start: int, end: int, leaves: int) -> list[int]:
            """Return canonical segment-tree nodes that exactly cover ``[start,end)``."""

            left = max(0, min(int(start), leaves)) + leaves
            right = max(0, min(int(end), leaves)) + leaves
            nodes: list[int] = []
            while left < right:
                if left & 1:
                    nodes.append(left)
                    left += 1
                if right & 1:
                    right -= 1
                    nodes.append(right)
                left //= 2
                right //= 2
            return nodes

    def _build_event_range_postings(self, event_scores: Tensor, stage_ids: Tensor) -> tuple[Tensor, int]:
            """Build predicted-event top-k postings for canonical time intervals.

            The extra stage group is the unconstrained view.  All remaining groups
            correspond to the *predicted* stage index, so this cache never reads
            scorer annotations.  A range is decomposed into disjoint tree nodes at
            serving time; the union of their local top-k lists contains the exact
            global top-k for the requested event/time/stage region.
            """

            n_epochs, event_count = event_scores.shape
            leaves = self._range_leaf_count(n_epochs)
            stage_count = len(STAGE_OPTIONS) + 1
            k = min(self.event_range_top_k, max(1, n_epochs))
            postings = torch.full(
                (event_count, stage_count, 2 * leaves, k),
                -1,
                device=event_scores.device,
                dtype=torch.long,
            )
            epoch_ids = torch.arange(leaves, device=event_scores.device, dtype=torch.long)
            in_night = epoch_ids < n_epochs
            stage_groups = torch.arange(stage_count, device=event_scores.device, dtype=torch.long)
            # The final group means all predicted stages.  The leaf tensor is
            # [event, stage-group, epoch], ready to be merged up the tree.
            stage_match = torch.zeros((stage_count, leaves), device=event_scores.device, dtype=torch.bool)
            stage_match[:-1, :n_epochs] = stage_ids.unsqueeze(0) == stage_groups[:-1].unsqueeze(1)
            stage_match[-1] = in_night
            leaf_ids = torch.full(
                (event_count, stage_count, leaves, k), -1, device=event_scores.device, dtype=torch.long
            )
            leaf_ids[..., 0] = epoch_ids.view(1, 1, leaves).expand(event_count, stage_count, leaves)
            leaf_ids = leaf_ids.masked_fill(~stage_match.view(1, stage_count, leaves, 1), -1)
            postings[:, :, leaves : 2 * leaves] = leaf_ids

            # Vectorized bottom-up merges avoid a Python loop over intervals.  The
            # index is tiny for an 8-hour PSG (1024 leaves) but supports arbitrary
            # recording lengths and stays on the model device.
            width = leaves
            while width > 1:
                parent_count = width // 2
                children = postings[:, :, width : 2 * width].reshape(event_count, stage_count, parent_count, 2 * k)
                safe_ids = children.clamp_min(0)
                score_source = event_scores.transpose(0, 1).unsqueeze(1).expand(-1, stage_count, -1)
                values = score_source.gather(
                    2,
                    safe_ids.reshape(event_count, stage_count, -1),
                ).reshape(event_count, stage_count, parent_count, 2 * k)
                values = values.masked_fill(children < 0, torch.finfo(values.dtype).min)
                choices = torch.topk(values, k=k, dim=-1, largest=True, sorted=True).indices
                postings[:, :, width // 2 : width] = children.gather(-1, choices)
                width //= 2
            return postings, leaves
