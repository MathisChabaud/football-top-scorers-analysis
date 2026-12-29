from src.pipeline.data import SCRAPE_STEPS, REBUILD_STEPS, scrape, rebuild
from src.core.logger import get_logger

logger = get_logger(__name__)


def main():

    logger.info("=== Scraping Understat (%d steps) ===", len(SCRAPE_STEPS))
    scrape()

    logger.info("=== Rebuilding data/processed/ (%d steps) ===", len(REBUILD_STEPS))
    rebuild()

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
