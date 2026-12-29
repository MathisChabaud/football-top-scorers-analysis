from src.pipeline.evaluate_models import evaluate_models
from src.core.logger import get_logger

logger = get_logger(__name__)


def main():

    logger.info("Starting model evaluation...")
    evaluate_models()


if __name__ == "__main__":
    main()