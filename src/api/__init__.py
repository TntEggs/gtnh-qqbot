"""Local HTTP interface for bot integrations."""

from .inventory_api import InventoryService, create_server

__all__ = ["InventoryService", "create_server"]
