"""Skull defect detection, reconstruction and implant design from pre-/post-op CT.

Conventions
-----------
* Volumes are ANTs images resampled to an isotropic grid with identity direction,
  so voxel index (i, j, k) maps to physical LPS mm as ``origin + index * spacing``.
* NumPy arrays from ANTs are indexed ``[x, y, z]`` (ITK order), not ``[z, y, x]``.
* Transforms follow the ANTs convention: a transform written as
  ``postop_to_preop_rigid.mat`` resamples the post-op image into pre-op space,
  and maps *points* from pre-op space to post-op space.
"""

__version__ = "1.0.0"
