# data/

No patient data is stored in this repository, and none should be committed.

To run the pipeline on real scans, place de-identified DICOM folders here, e.g.

```
data/raw/<case>/preop/    DICOM files of the pre-operative head CT
data/raw/<case>/postop/   DICOM files of the post-operative head CT
```

and add the case to `configs/default.yaml`. Everything below `data/` except this file is
ignored by git (see `.gitignore`).

To see the algorithm without any patient data, run the synthetic demo instead:

```bash
python scripts/demo_synthetic.py
```
