"""Upgrade decision-support metadata and social constraints without resetting business data."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.migrations import upgrade
from app.services import Service


def main():
    service = Service()
    try:
        upgrade(service.db, service.redis)
        print("LocalLife business-boundary migration complete.")
    finally:
        service.close()


if __name__ == "__main__":
    main()
