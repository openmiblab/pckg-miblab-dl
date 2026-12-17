import numpy as np
import dbdicom as db

import miblab_dl as dl
from miblab_dl import impactseg



def test_impactseg():
    # Download ZIP file to temp directory
    folder = dl.fetch('Dixon')

    # Read DICOM data in the correct order. 
    dicom_series = db.series(folder, contains='out_phase')[0]
    volume = db.volume(dicom_series, verbose=0)

    label_img = impactseg(volume.values, affine=volume.affine, task='coarse-3d', verbose=True)
    print(np.sum(label_img))
    #assert np.sum(label_img) == 79556255


if __name__=='__main__':
    test_impactseg()
    print('impactseg passed all tests..')
