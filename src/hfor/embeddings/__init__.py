"""Phase 3 dense self-supervised visual embeddings and hierarchical feature extraction."""

from __future__ import annotations

from hfor.embeddings.encoders import (
    DenseVisualEncoder,
    MultiScalePatchEncoder,
    TimmDinov2Encoder,
    build_encoder,
    cache_dinov2_weights,
    resolve_encoder_device,
)
from hfor.embeddings.extractor import (
    HierarchicalEmbeddingExtractor,
    attach_embeddings_to_graph,
    build_embedding_ref,
)
from hfor.embeddings.types import (
    DenseFeatureOutput,
    Dinov2Config,
    EmbeddingBackend,
    EmbeddingConfig,
    MultiScalePatchConfig,
    NodeEmbedding,
    NodeExtractionMode,
    ObjectEmbeddingBundle,
    TileEmbedding,
)

__all__ = [
    "DenseFeatureOutput",
    "DenseVisualEncoder",
    "Dinov2Config",
    "EmbeddingBackend",
    "EmbeddingConfig",
    "HierarchicalEmbeddingExtractor",
    "MultiScalePatchConfig",
    "MultiScalePatchEncoder",
    "NodeEmbedding",
    "NodeExtractionMode",
    "ObjectEmbeddingBundle",
    "TileEmbedding",
    "TimmDinov2Encoder",
    "attach_embeddings_to_graph",
    "build_embedding_ref",
    "build_encoder",
    "cache_dinov2_weights",
    "resolve_encoder_device",
]
