"""Add a pushed repo to an HF collection, skipping repos already in it.

Re-pushing is the normal case here, so the item is usually already a member.
Checking first keeps the run from claiming it added something it did not, and
avoids a POST that the hub would only reject (409) or ignore.
"""


def ensure_in_collection(api, collection_slug: str, item_id: str, item_type: str) -> bool:
    """Add item_id to the collection if absent. True if it was added."""
    collection = api.get_collection(collection_slug)
    if any(item.item_id == item_id for item in collection.items):
        print(f"Already in collection: {collection_slug}")
        return False

    api.add_collection_item(
        collection_slug=collection_slug,
        item_id=item_id,
        item_type=item_type,
        exists_ok=True,
    )
    print(f"Added to collection: https://huggingface.co/collections/{collection_slug}")
    return True
