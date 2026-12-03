"""Check original camera reference and photon coding before pressure reconstruction."""

from dataclasses import dataclass

import numpy as np

from . import detector
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, RAW_IMAGE_FAMILIES, float_value, int_value, points


@dataclass(frozen=True)
class OriginalReference:
    expected: np.ndarray
    measured: np.ndarray
    residual: np.ndarray
    sigma: np.ndarray
    flags: np.ndarray
    status: np.ndarray
    report: dict


def compare_reference(capture,options):
    family = options.get('family','flat')
    values = capture.array(family) if family in ('dark','flat') else None
    if values is None or len(values)<4:
        raise InputError('Choose at least four original dark or flat references for a truly independent check.')
    index = int_value(options.get('reference_frame',len(values)-1),'Independently withheld reference frame',0,len(values)-1)
    keep = np.arange(len(values))!=index
    supported = capture.support(family)&(values<capture.sensor['adc_ceiling_adu'])
    training = np.where(supported[keep],values[keep],np.nan)
    expected = detector.robust_median(training)
    variability = detector.MAD_SCALE*detector.robust_median(np.abs(training-expected))
    photons = np.zeros(capture.shape)
    if family=='flat':
        dark = detector.calibrate(capture,options)
        photons = np.maximum(expected-dark.dark,0.)/capture.sensor['gain_e_per_adu']
    bound = np.sqrt(variability*variability+photons+capture.sensor['read_noise_adu']**2)
    original = values[index]
    delta = original-expected
    sigma = np.divide(delta,bound,out=np.zeros(capture.shape),where=np.isfinite(bound)&(bound>0))
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    mark(flags,~supported[index],Reason.MISSING_FRAME)
    mark(flags,supported[keep].sum(axis=0)<3,Reason.PARTNER_MISSING)
    if family=='flat':
        mark(flags,~dark.dark_support,Reason.MISSING_DARK)
    limit = float_value(options.get('calibration_frame_residual_sigma',4.),'Maximum optical camera reference residual in sigma',.5,18.)
    present = flags==0
    status = np.select((present&(np.abs(sigma)<=limit),present&(np.abs(sigma)>limit)),(1,2),default=0)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    return OriginalReference(expected,original,delta,sigma,flags,status,{
        'independent_reference_family':family,'withheld_original_frame':capture.clock(family,index),
        'training_reference_origins':[capture.clock(family,i) for i in range(len(keep)) if keep[i]],
        'maximum_independent_deviation_sigma':limit,'real_supported_camera_reference_cells':int(present.sum()),
        'real_camera_reference_failure_pixels':int(np.count_nonzero(status==2)),
        'selected_native_point':{'coordinates':[x,y],'independent_code':int(original[y,x]),
                   'predicted_code':float(expected[y,x]) if present[y,x] else None, 'independent_reference_state':int(status[y,x])}})


def detector_censoring(capture,options):
    family = options.get('family','gates')
    available = capture.array(family) if family in RAW_IMAGE_FAMILIES else None
    if available is None:
        raise InputError('Select a recorded raw optical detector family with native sensor codes.')
    _,state = capture.state(options.get('state'))
    if family=='gates':
        indexes = [ix for ix,_ in capture.state_gates(state.key)]
    elif family in ('red','reference'):
        indexes = [capture.state(state.key)[0]]
    else:
        indexes = list(range(len(available)))
    raw = available[indexes]
    exists = capture.support(family)[indexes]
    ceiling = capture.sensor['adc_ceiling_adu']
    focus = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    support = exists&focus
    clips = support & (raw>=ceiling)
    zero = support & (raw==0)
    support_count = support.sum(axis=0)
    clipped = clips.sum(axis=0)
    black = zero.sum(axis=0)
    use = support&~clips&~zero
    lowest = np.min(np.where(use,raw,np.inf),axis=0)
    highest = np.max(np.where(use,raw,-np.inf),axis=0)
    observed_span = np.zeros(capture.shape)
    np.subtract(highest,lowest,out=observed_span,where=use.any(axis=0))
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~focus,Reason.OUTSIDE_REGION)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    original_statistics = [{'actual_original':capture.clock(family,i),'covered_original_counts':int(exists[pos].sum()),
                            'clip_limit_codes':int(clips[pos].sum()),'zero_codes':int(zero[pos].sum()),
                            'held_native_source_uint16':int(raw[pos,y,x]),'actually_observed':bool(exists[pos,y,x])}
                           for pos,i in enumerate(indexes)]
    report = {'actual_optical_detector_code_family':family,'physical_camera_adc_clip_limit_adu':ceiling,
              'real_covered_and_clipped_codes':int(clipped.sum()),'real_native_zero_codes':int(black.sum()),
              'actually_supported_codes':int(support_count.sum()),'unobserved_source_codes':int(np.count_nonzero(~exists&focus)),
              'original_order_and_counts':original_statistics,'native_source_point':[x,y]}
    return support_count,clipped,black,observed_span,flags,report
