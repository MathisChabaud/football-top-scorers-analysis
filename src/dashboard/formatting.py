def color_delay(val):
    """
    Colors the delay column in the dashboard based on the value.
    """

    if val <= -1:
        return "background-color: green"
    elif val <= 0:
        return "background-color: yellow"
    elif val <= 1:
        return "background-color: orange"
    else:
        return "background-color: red"
