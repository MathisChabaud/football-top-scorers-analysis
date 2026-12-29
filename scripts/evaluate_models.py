from src.pipeline.evaluate_models import evaluate_models
from src.core.logger import logger


def main():

    logger.info("Starting model evaluation...")
    evaluate_models()


if __name__ == "__main__":
    main()