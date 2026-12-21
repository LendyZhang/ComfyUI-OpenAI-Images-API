from .client_node import OpenAIImagesClientNode
from .discovery_nodes import GufoListLorasNode, OpenAIImagesListModelsNode
from .edit_node import OpenAIImagesEditNode
from .generate_node import OpenAIImagesGenerateNode
from .lora_node import GufoLoraStackNode
from .reference_images_node import OpenAIImagesReferenceListNode

NODE_CLASS_MAPPINGS = {
    "OpenAIImagesClientNode": OpenAIImagesClientNode,
    "OpenAIImagesGenerateNode": OpenAIImagesGenerateNode,
    "OpenAIImagesEditNode": OpenAIImagesEditNode,
    "OpenAIImagesReferenceListNode": OpenAIImagesReferenceListNode,
    "GufoLoraStackNode": GufoLoraStackNode,
    "OpenAIImagesListModelsNode": OpenAIImagesListModelsNode,
    "GufoListLorasNode": GufoListLorasNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OpenAIImagesClientNode": "OpenAI Images API Client",
    "OpenAIImagesGenerateNode": "OpenAI Images Generate",
    "OpenAIImagesEditNode": "OpenAI Images Edit",
    "OpenAIImagesReferenceListNode": "OpenAI Images Reference List",
    "GufoLoraStackNode": "Gufo LoRA Stack",
    "OpenAIImagesListModelsNode": "OpenAI Images List Models",
    "GufoListLorasNode": "Gufo List LoRAs",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
