"""Pressure-sensitive and pressure-insensitive optical channels from independent original exposures."""

from dataclasses import dataclass

import numpy as np

from .detector import observe
from .layers import Reason, mark
from .native import InputError, float_value


@dataclass(frozen=True)
class Ratio:
    reference: np.ndarray
    response: np.ndarray
    inverse_ratio: np.ndarray
    optical_sd: np.ndarray
    flags: np.ndarray
    red_flags: np.ndarray
    reference_flags: np.ndarray
    state: object

    @property
    def value(self):
        return self.inverse_ratio

    @property
    def sd(self):
        return self.optical_sd

    @property
    def valid(self):
        return self.flags==0

    def public(self):
        return {'red_original_time_s':self.state.red_time_s,'reference_original_time_s':self.state.reference_time_s,
                'red_exposure_ms':self.state.red_exposure_ms,'reference_exposure_ms':self.state.reference_exposure_ms,
                'independent_photodiode_dose':self.state.independent_dose,'common_qualified_pixels':int(self.valid.sum()),
                'red_qualified_pixels':int(np.count_nonzero(self.red_flags==0)),
                'reference_qualified_pixels':int(np.count_nonzero(self.reference_flags==0))}


def read(capture,camera,settings,state=None):
    index,recorded = capture.state(state if state is not None else settings.get('state'))
    if capture.array('red') is None or capture.array('reference') is None:
        raise InputError('Both pressure-sensitive and independent reference channel originals are needed.')
    red = observe(capture,camera,index,'red')
    reference = observe(capture,camera,index,'reference')
    tested = float_value(settings.get('minimum_colour_counts',35.),'Minimum dark corrected colour channel signal',1.,16000.)
    simultaneous = float_value(settings.get('maximum_colour_clock_gap_s',.01),'Maximum difference between independent channel windows',.00001,10.)
    qualifies_clock = (recorded.red_time_s is not None and recorded.reference_time_s is not None
                        and abs(recorded.red_time_s-recorded.reference_time_s)<=simultaneous)
    flags = red.flags|reference.flags
    mark(flags,(flags==0)&((red.value<tested)|(reference.value<tested)),Reason.LOW_OPEN_SIGNAL)
    if not qualifies_clock:
        mark(flags,np.ones(capture.shape,dtype=bool),Reason.INCOMPLETE_REPEAT)
    valid = flags==0
    scale = np.divide(reference.value,red.value,out=np.zeros(capture.shape),where=valid)
    error_squared = np.divide(reference.variance,red.value**2,out=np.zeros(capture.shape),where=valid)
    error_squared += np.divide(red.variance*scale**2,red.value**2,out=np.zeros(capture.shape),where=valid)
    return Ratio(reference.value,red.value,scale,np.sqrt(error_squared),flags,red.flags,reference.flags,recorded)
