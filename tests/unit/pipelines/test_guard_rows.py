"""The guard row TypedDicts of pipelines/guard/common.py against the metrics JSON's key orders the tests
state (POSE_ROW, MASK_ROW, PREPROCESS_ROW, SCAIL2_ROW, SCAIL2_REFERENCE, SCAIL2_EXTRA_REFERENCE,
SCAIL2_OBJECT and MASK_REFERENCE in tests/guard_fakes.py): the same keys in the same order, so the annotations cannot drift
from the JSON the guard tests hold to those orders (tests/unit/pipelines/test_guard_split.py,
test_guard.py, test_guard_reference.py and test_guard_scail2.py):

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_guard_rows.py
"""
import guard_fakes
import pytest

from bcvideonodes.pipelines.guard import common


@pytest.mark.parametrize("row, keys", [("PoseRow", "POSE_ROW"), ("MaskRow", "MASK_ROW"),
                                       ("PreprocessRow", "PREPROCESS_ROW"), ("Scail2Row", "SCAIL2_ROW"),
                                       ("Scail2Reference", "SCAIL2_REFERENCE"),
                                       ("Scail2ExtraReference", "SCAIL2_EXTRA_REFERENCE"),
                                       ("Scail2Object", "SCAIL2_OBJECT"),
                                       ("MaskReference", "MASK_REFERENCE")])
def test_the_row_typeddict_has_the_keys_of_its_tuple_in_order(row, keys):
    assert tuple(getattr(common, row).__annotations__) == getattr(guard_fakes, keys)
