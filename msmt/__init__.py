"""MSMT-BHNet integration for Ultralytics 8.3.253."""

ULTRALYTICS_VERSION = "8.3.253"


def check_version():
    import ultralytics
    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise RuntimeError(
            f"This integration requires ultralytics=={ULTRALYTICS_VERSION}; "
            f"found {ultralytics.__version__}. Install requirements.txt."
        )
