# neuradynamics/storage/qdrant.py

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from neuradynamics.config import settings
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

class QdrantHelper:
    def __init__(self):
        self.collection = settings.QDRANT_COLLECTION

        self.client = QdrantClient(
            url=settings.QDRANT_API_URL,
            api_key=settings.QDRANT_API_KEY,
            prefer_grpc=False   # safer for cloud
        )

        self._ensure_collection()

    def _ensure_collection(self):
        try:
            collections = self.client.get_collections().collections
            names = [c.name for c in collections]

            if self.collection not in names:
                # default embedding dimension: 1536
                self.client.recreate_collection(
                    collection_name=self.collection,
                    vectors_config=rest.VectorParams(
                        size=1536,
                        distance=rest.Distance.COSINE
                    )
                )
                
                # Create payload index for filename to enable filtering
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name="metadata.filename",
                    field_schema=rest.PayloadSchemaType.KEYWORD
                )
                
                logger.info(f"Created Qdrant collection '{self.collection}' with index on metadata.filename.")

        except Exception as e:
            logger.error(f"Error ensuring Qdrant collection: {e}")
            raise

    def upsert_documents(self, docs: List[Dict]):
        try:
            points = [
                rest.PointStruct(
                    id=d["id"],
                    vector=d["vector"],
                    payload=d["payload"]
                )
                for d in docs
            ]

            self.client.upsert(
                collection_name=self.collection,
                points=points
            )
            logger.info(f"Upserted {len(docs)} docs into Qdrant.")

        except Exception as e:
            logger.error(f"Upsert failed: {e}")
            raise

    def search(self, vector: List[float], limit: int = 5):
        """
        CORRECT search API for your Qdrant client version.
        This version supports:
            client.search(collection_name, query_vector, limit)
        """
        try:
            results = self.client.search(
                collection_name=self.collection,
                query_vector=vector,
                limit=limit
            )

            cleaned = []
            for r in results:
                cleaned.append({
                    "id": r.id,
                    "score": r.score,
                    "payload": r.payload
                })

            return cleaned

        except Exception as e:
            logger.error(f"Qdrant search failed: {e}")
            raise

    def delete_collection(self):
        """Deletes and recreates the collection to clear all data."""
        try:
            self.client.delete_collection(self.collection)
            self._ensure_collection()
            logger.info(f"Deleted and recreated collection '{self.collection}'.")
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            raise

    def delete_file(self, filename: str):
        """Deletes all points associated with a specific filename."""
        try:
            self.client.delete(
                collection_name=self.collection,
                points_selector=rest.FilterSelector(
                    filter=rest.Filter(
                        must=[
                            rest.FieldCondition(
                                key="metadata.filename",
                                match=rest.MatchValue(value=filename)
                            )
                        ]
                    )
                )
            )
            logger.info(f"Deleted file '{filename}' from Qdrant.")
        except Exception as e:
            logger.error(f"Failed to delete file '{filename}': {e}")
            raise

    def list_files(self) -> List[str]:
        """Lists all unique filenames in the collection."""
        try:
            # Scroll through all points to find unique filenames.
            # Note: In a production system, you'd want a separate metadata store or
            # use the facet API if available/efficient. For this demo, scrolling is okay.
            filenames = set()
            offset = None
            while True:
                points, offset = self.client.scroll(
                    collection_name=self.collection,
                    scroll_filter=None,
                    limit=100,
                    with_payload=True,
                    with_vectors=False,
                    offset=offset
                )
                for p in points:
                    if p.payload and "metadata" in p.payload:
                        fname = p.payload["metadata"].get("filename")
                        if fname:
                            filenames.add(fname)
                
                if offset is None:
                    break
            
            return sorted(list(filenames))
        except Exception as e:
            logger.error(f"Failed to list files: {e}")
            return []
