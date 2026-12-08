# Shim: expose the project's sheet trainers to nnU-Net's trainer discovery.
from nnunet_comparison.trainers.nnUNetTrainerSheet import (  # noqa: F401
    nnUNetTrainerSheetBase, nnUNetTrainerSheetSSL, nnUNetTrainerSheetGeo, nnUNetTrainerSheetGeoFast,
    nnUNetTrainerSheetGeoScratch)
