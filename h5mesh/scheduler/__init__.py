"""CPU reference budget; GPU and paid work are not executable."""
def validate_reference_budget(device, seconds, paid):
    if device != "cpu" or type(seconds) is not int or not 1 <= seconds <= 60 or type(paid) is not int or paid != 0:
        raise ValueError("reference runs require CPU, 1–60 seconds and zero spend")
