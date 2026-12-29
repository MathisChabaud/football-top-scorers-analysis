from src.core.config import DELAY_COLOR_THRESHOLDS


def color_delay(val):
    """
    Colors the delay column in the dashboard based on the value.
    """

    green_max, yellow_max, orange_max = DELAY_COLOR_THRESHOLDS

    if val <= green_max:
        return "background-color: green"
    elif val <= yellow_max:
        return "background-color: yellow"
    elif val <= orange_max:
        return "background-color: orange"
    else:
        return "background-color: red"
