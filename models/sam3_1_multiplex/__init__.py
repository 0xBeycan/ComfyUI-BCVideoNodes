"""Imports nothing on purpose: importing the package triggers neither E1 (the detection folder's
registration, which loader.py pulls in through models/common/download.py) nor E3 (the SAM 3.1
tracker import of pipelines/sam3_1_multiplex/track.py); tests/test_import_time.py measures both.
SAM 3.1 Multiplex is not registered: the pipeline and the full-clear hook import its loader."""
