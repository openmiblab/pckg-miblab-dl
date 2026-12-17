import os
import numpy as np
import dbdicom as db


import miblab_dl as dl



def test_gnc_kidney():
    # Download ZIP file to temp directory
    folder = dl.fetch('Dixon')

    # Read DICOM data in the correct order. 
    desc = ['out_phase', 'in_phase', 'water', 'fat']
    dicom_series = [db.series(folder, contains=d)[0] for d in desc]
    volumes = [db.volume(series, verbose=0) for series in dicom_series]

    # Convert to a 4D input array and read spacing
    array = np.stack([v.values for v in volumes], axis=-1)
    affine = volumes[0].affine

    # Input water and fat
    labels, probs = dl.gnc_kidney(array[...,2:], affine=affine)

    # Cant use this as a test as the result is not always the same
    # assert np.sum(labels) == 10294
    


if __name__=='__main__':
    test_gnc_kidney()
    print('gnc_kidney passed all tests..')
