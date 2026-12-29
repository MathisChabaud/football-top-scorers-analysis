import argparse

from src.pipeline.data import check_rebuild_inputs, planned_rebuild_writes, rebuild
from src.core.config import PROCESSED_DATA_DIR
from src.core.logger import get_logger

logger = get_logger(__name__)


def main():

    parser = argparse.ArgumentParser(
        description="Rebuild data/processed/ from the committed raw data, offline."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the files that would be written, then exit without writing.",
    )
    parser.add_argument(
        "--out-dir",
        default=PROCESSED_DATA_DIR,
        help="Folder to write to, created if needed (default: %(default)s).",
    )
    args = parser.parse_args()

    check_rebuild_inputs()

    if args.dry_run:
        logger.info("Dry run: nothing will be written.")
        for output, action in planned_rebuild_writes(args.out_dir):
            logger.info("  would %s %s", action, output)
        return

    rebuild(args.out_dir)

    logger.info("%s rebuilt. No network access was used.", args.out_dir)


if __name__ == "__main__":
    main()
