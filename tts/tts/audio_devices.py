import sounddevice as sd


def lookup_output_device(query):
    if query == "default":
        return sd.default.device[1]
    needle = query.lower()
    matches = [
        idx for idx, dev in enumerate(sd.query_devices())
        if needle in dev["name"].lower() and dev["max_output_channels"] > 0
    ]
    return matches[0] if matches else None
