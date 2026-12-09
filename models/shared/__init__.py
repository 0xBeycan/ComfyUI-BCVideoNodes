"""What ComfyUI-BCNodes and ComfyUI-BCVideoNodes share, byte for byte the same in both: the model center (center.py:
one copy of each model file in the process, whichever pack loads it) and the models both packs load (sam3.py; the
pose models, pose_checkpoint.py and sapiens2.py). It imports nothing of either pack, so each pack works alone.

A change here goes into both packs in the same job, and VERSION (center.py) moves with any change to what an entry
holds or how it is built; tools/check_shared_models.py, run with the other pack's checkout, fails when the two
folders differ or when a model file both packs name is not defined here."""
