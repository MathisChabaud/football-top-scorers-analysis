from src.pipeline.evaluate_strategies import evaluate_strategies
from src.core.logger import logger


def main():
    logger.info("Creating results dataset...")
    evaluate_strategies()


if __name__ == "__main__":
    main()