"""File formats: BART's CFL, ISMRMRD raw data, DICOM and NIfTI images.

Images and k-space are tensors in bartorch's C-order layout; geometry is a
``(4, 4)`` affine from voxel indices ``(x, y, z)`` to RAS millimetres, which
every image reader returns and every image writer takes.  CFL arrays are NumPy
arrays in BART's own dimension order.  ISMRMRD raw data is read from a file or
from the stream a scanner sends.  ISMRMRD, DICOM and NIfTI need the ``io``
extra.  :func:`read_series` pairs the magnitude and phase, or real and
imaginary, images of a series into one complex tensor, with phase in radians
and the acquisition an analysis needs.
"""

from ._cfl import readcfl, writecfl
from ._dicom import Images, read_dicom, to_dicom, write_dicom
from ._mrd import MrdRaw, read_mrd, read_mrd_stream
from ._nifti import read_nifti, write_nifti
from ._series import Acquisition, Series, read_series

__all__ = [
    "Acquisition",
    "Images",
    "MrdRaw",
    "Series",
    "read_dicom",
    "read_mrd",
    "read_mrd_stream",
    "read_nifti",
    "read_series",
    "readcfl",
    "to_dicom",
    "write_dicom",
    "write_nifti",
    "writecfl",
]
