from __future__ import annotations

import numpy as np

from ..core.image_codec import split_image_batch
from ..core.tensor_bridge import to_numpy
from ..core.types import ReferenceImageList
from ..core.validation import GUFO_MAX_EDIT_IMAGES


class OpenAIImagesReferenceListNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "prev_refs": ("OPENAI_IMAGES_REFS",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("OPENAI_IMAGES_REFS", "INT")
    RETURN_NAMES = ("refs", "count")
    FUNCTION = "pack"
    CATEGORY = "OpenAI Images API"

    def pack(
        self,
        image,
        prev_refs: ReferenceImageList | None = None,
        image_2=None,
        image_3=None,
        image_4=None,
    ):
        collected: list[np.ndarray] = []
        if prev_refs is not None:
            collected.extend(prev_refs.images)

        for img_input in (image, image_2, image_3, image_4):
            if img_input is not None:
                collected.extend(split_image_batch(to_numpy(img_input)))

        if len(collected) > GUFO_MAX_EDIT_IMAGES:
            raise ValueError(
                f"Reference image list exceeds maximum of {GUFO_MAX_EDIT_IMAGES} images "
                f"(got {len(collected)})."
            )

        refs = ReferenceImageList(images=tuple(collected))
        return (refs, len(collected))
