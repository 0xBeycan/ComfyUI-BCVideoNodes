"""Imports nothing on purpose: importing the package triggers neither E1 (the detection folder's
registration, models/common/download.py) nor E3 (the SAM 3.1 tracker import in track.py);
tests/test_import_time.py measures both."""
