"""Independent thermometer, gas fraction and gauge readings on their recorded clock."""

from dataclasses import dataclass

import numpy as np

from .layers import Reason, mark
from .native import InputError, float_value


@dataclass(frozen=True)
class ObservedField:
    values: np.ndarray
    valid: np.ndarray
    flags: np.ndarray
    time_s: float | None
    physical_name: str
    unit: str

    def read(self,x,y):
        known = bool(self.valid[y,x])
        return {'native_column_row':[x,y],'channel':self.physical_name,'value':float(self.values[y,x]) if known else None,
                'observed_s':self.time_s,'unit':self.unit,'original_supported':known,'flags':int(self.flags[y,x])}


@dataclass(frozen=True)
class LocalEnvironment:
    temperature: ObservedField
    oxygen: ObservedField
    state: object
    scoped_clock_s: float

    def public(self):
        return {'state':self.state.public(),'accepted_clock_offset_s':self.scoped_clock_s,
                'temperature_supported_pixels':int(self.temperature.valid.sum()),'oxygen_supported_pixels':int(self.oxygen.valid.sum()),
                'temperature_frame_time_s':self.temperature.time_s,'oxygen_frame_time_s':self.oxygen.time_s}


def _field(capture,index,physical,seconds,subject,name,unit,maximum_skew):
    flags = np.zeros(capture.shape,dtype=np.uint16)
    source = capture.array(physical)
    if source is None or seconds is None:
        mark(flags,np.ones(capture.shape,dtype=bool),Reason.PARTNER_MISSING)
        return ObservedField(np.zeros(capture.shape),flags==0,flags,seconds,name,unit)
    values,mask = capture.frame(index,physical)
    mark(flags,~mask,Reason.MISSING_FRAME)
    if abs(subject-seconds)>maximum_skew:
        mark(flags,np.ones(capture.shape,dtype=bool),Reason.INCOMPLETE_REPEAT)
    return ObservedField(values,flags==0,flags,seconds,name,unit)


def at_state(capture,options,key=None):
    index,state = capture.state(key if key is not None else options.get('state'))
    step = float_value(options.get('maximum_environment_clock_gap_s',.02),'Maximum separation from independent physical observation in seconds',1e-6,15.)
    temp = _field(capture,index,'temperature',state.temperature_time_s,state.time_s,'Film temperature','°C',step)
    fraction = _field(capture,index,'oxygen',state.oxygen_time_s,state.time_s,'Oxygen mole fraction','fraction',step)
    return LocalEnvironment(temp,fraction,state,step)


def nearest_tap(capture, state, point, role=None):
    references = tuple(tap for tap in capture.taps if tap.state==state and (role is None or role==tap.role))
    if not references:
        return None
    def distance(ref):
        return float(np.hypot(ref.pixel[0]-point[0],ref.pixel[1]-point[1]))
    return min(references,key=distance)


def timestamp_link(capture,tap,allowed):
    _,state = capture.state(tap.state)
    return abs(tap.time_s-state.time_s)<=allowed


def physical_taps(capture,roles=None,states=None):
    interested = set(roles) if roles is not None else {'training','witness','monitor'}
    return tuple(row for row in capture.taps if row.role in interested and (states is None or row.state in states))


def filter_taps(capture, options, roles):
    threshold = float_value(options.get('maximum_gauge_sync_gap_s',.034),'Maximum pressure gauge clock offset',1e-7,10.)
    raw = physical_taps(capture,roles)
    good = tuple(one for one in raw if timestamp_link(capture,one,threshold))
    if not good:
        raise InputError('No independent, synchronized pressure gauges match the requested evidence role.')
    return good,tuple(one.public() for one in raw if one not in good)
