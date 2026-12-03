"""Independent camera correction for original gates and the two optical channels."""

from dataclasses import dataclass
import warnings

import numpy as np

from .layers import Reason, mark
from .native import InputError, int_value


MAD_SCALE = 1.482602218505602


def robust_median(data,axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','All-NaN slice encountered')
        return np.nanmedian(data,axis=axis)


@dataclass(frozen=True)
class Signal:
    raw: np.ndarray
    support: np.ndarray
    value: np.ndarray
    variance: np.ndarray
    valid: np.ndarray
    flags: np.ndarray


@dataclass(frozen=True)
class Camera:
    dark: np.ndarray
    dark_std: np.ndarray
    dark_count: np.ndarray
    dark_support: np.ndarray
    gain: np.ndarray
    flat_count: np.ndarray
    flat_support: np.ndarray
    ceiling: float
    gain_e_per_adu: float
    read_noise_adu: float

    def transform(self, raw, support, normalization):
        flags = np.zeros(raw.shape,dtype=np.uint16)
        mark(flags,~support,Reason.MISSING_FRAME)
        mark(flags,support&~self.dark_support,Reason.MISSING_DARK)
        mark(flags,support&~self.flat_support,Reason.MISSING_OPEN)
        mark(flags,support&(raw>=self.ceiling),Reason.CODE_AT_CEILING)
        valid = flags==0
        scale = self.gain*normalization
        signal = raw.astype(float)-self.dark
        measured = signal/scale
        variance = (np.maximum(signal,0.)/self.gain_e_per_adu+self.dark_std**2+self.read_noise_adu**2)/scale**2
        return Signal(raw,support,np.where(valid,measured,np.nan),np.where(valid,variance,np.nan),valid,flags)


def _references(capture,family,limit):
    data = capture.array(family)
    if data is None or len(data)<3:
        raise InputError(f'Choose a scan with independent raw {family} reference exposures.')
    keep = capture.support(family)&(data<limit)
    return data,keep


def _reference_stats(raw,keep):
    original = np.where(keep,raw,np.nan)
    center = robust_median(original)
    scatter = MAD_SCALE*robust_median(np.abs(original-center))
    support = keep.sum(axis=0)
    return center,scatter,support


def calibrate(capture,options=None):
    config = options or {}
    sensor = capture.sensor
    limit = sensor['adc_ceiling_adu']
    dark,raw_dark = _references(capture,'dark',limit)
    flat,raw_flat = _references(capture,'flat',limit)
    confirmed = int_value(config.get('minimum_camera_references',3),'Minimum physical references',3,110)
    offset,noise,valid_dark = _reference_stats(dark,raw_dark)
    good_dark = valid_dark>=confirmed
    values = flat-offset
    training = raw_flat&good_dark&(values>0)
    flat_offset,_,valid_flat = _reference_stats(values,training)
    bright = valid_flat>=confirmed
    if not bright.any():
        raise InputError('There are too few independently illuminated flat observations for a gain map.')
    normalized = flat_offset/np.median(flat_offset[bright])
    bright &= (normalized>.25)&(normalized<4.)
    return Camera(np.where(good_dark,offset,0.),np.where(good_dark,noise,0.),valid_dark,good_dark,
                  np.where(bright,normalized,1.),valid_flat,bright,limit,sensor['gain_e_per_adu'],sensor['read_noise_adu'])


def observe(capture,model,index,family='gates'):
    plane,mask = capture.frame(index,family)
    if family=='gates':
        normalization = capture.gates[index].dose
    elif family in ('red','reference'):
        state = capture.states[index]
        exposure = state.red_exposure_ms if family=='red' else state.reference_exposure_ms
        normalization = exposure*state.independent_dose
    elif family in ('dark','flat'):
        normalization = 1.
    else:
        raise InputError('Independent temperature and oxygen readings must retain their own original units.')
    return model.transform(plane,mask,normalization)


def temporal_pixel(capture,family,coordinates,model):
    col,row = coordinates
    stack = capture.array(family)
    if stack is None:
        raise InputError('The requested channel was not independently observed.')
    rows = []
    for index in range(len(stack)):
        if family in ('temperature','oxygen'):
            frame,mask = capture.frame(index,family)
            code = float(frame[row,col])
            good = bool(mask[row,col])
            data = {'raw_code':code,'calibrated_value':code if good else None,'usable':good,
                    'independent_original_support':good,'variance':None}
        else:
            original = observe(capture,model,index,family)
            good = bool(original.valid[row,col])
            data = {'raw_code':int(original.raw[row,col]),'calibrated_value':float(original.value[row,col]) if good else None,
                    'usable':good,'independent_original_support':bool(original.support[row,col]),
                    'variance':float(original.variance[row,col]) if good else None}
        rows.append(capture.clock(family,index)|data)
    return rows
