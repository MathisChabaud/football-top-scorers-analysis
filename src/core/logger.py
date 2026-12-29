import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)


def get_logger(name):
    """
    Return the logger of a module, to be called as get_logger(__name__).
    Importing this module sets the format, so a script or a notebook has nothing to configure.
    """

    return logging.getLogger(name)
