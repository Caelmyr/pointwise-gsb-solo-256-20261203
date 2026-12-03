"""Compare optical pressure timelines and independent lag receipts on common original clocks."""

from dataclasses import dataclass

import numpy as np

from . import environment, pressure, time_response
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, key_value, points


@dataclass(frozen=True)
class StateChange:
    change: np.ndarray
    local_rate: np.ndarray
    time_at_high: np.ndarray
    maximum: np.ndarray
    count: np.ndarray
    flags: np.ndarray
    details: dict


def _timeline(capture,options):
    records = environment.physical_taps(capture,{'monitor'})
    if not records:
        raise InputError('A time profile needs physical gauge readings on an actual observation series.')
    title = key_value(options.get('tap',records[0].name),'Recorded chamber tap across states')
    found = tuple(row for row in records if row.name==title)
    tolerance = float_value(options.get('maximum_gauge_sync_gap_s',.034),'Maximum recorded camera and tap offset',1e-7,10.)
    proper = tuple(tap for tap in found if environment.timestamp_link(capture,tap,tolerance))
    if len(proper)<3:
        raise InputError('Retain at least three actually linked pressure tap states for the timeline.')
    return tuple(sorted(proper,key=lambda one:one.time_s))


def native_timeline(capture,options,other=None):
    source = _timeline(capture,options)
    readings,calibrated_by = time_response._roster(capture,options,other,source)
    scope = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    array = np.stack([row.absolute_kpa for row in readings])
    keep = np.stack([row.valid for row in readings])&scope
    time = np.array([row.environment.state.time_s for row in readings])
    if np.any(np.diff(time)<=0):
        raise InputError('Optical timeline states must follow actual recorded physical time.')
    n = keep.sum(axis=0)
    tags = np.where(keep,array,-np.inf)
    peak_i = np.argmax(tags,axis=0)
    peak = np.take_along_axis(tags,peak_i[None,...],axis=0)[0]
    maximum_epoch = time[peak_i]
    authoritative = keep[-1]&keep[0]
    true_change = array[-1]-array[0]
    rate = np.zeros(capture.shape)
    pair_data = []
    full = np.zeros(capture.shape,dtype=bool)
    for index in range(1,len(time)):
        common = keep[index-1]&keep[index]
        reduced = (array[index]-array[index-1])/(time[index]-time[index-1])
        take = common&(np.abs(reduced)>np.abs(rate))
        rate = np.where(take,reduced,rate)
        full |= common
        pair_data.append({'first_state':source[index-1].state,'later_state':source[index].state,
                          'camera_eligible_before_after_cells':int(common.sum()),'actual_step_duration_s':float(time[index]-time[index-1]),
                          'earlier_physical_pressure_kpa':source[index-1].pressure_kpa,'later_physical_pressure_kpa':source[index].pressure_kpa})
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~scope,Reason.OUTSIDE_REGION)
    mark(flags,n<2,Reason.PARTNER_MISSING)
    min_count = int_value(options.get('minimum_complete_trend_states',3),'Number of actual pressure states for timeline',2,72)
    mark(flags,(n<min_count)|~authoritative|~full,Reason.UNRESOLVED_GEOMETRY)
    x,y = points(options.get('point',list(source[0].pixel)),capture.shape)
    trace = [{'state':datum.state,'camera_time_s':item.environment.state.time_s,'gauge_time_s':datum.time_s,
              'independent_pressure_tap_kpa':datum.pressure_kpa,'optical':item.at(x,y)} for datum,item in zip(source,readings)]
    return StateChange(true_change,rate,maximum_epoch,peak,n,flags,{
                    'meaning_of_rates':'Only adjacent actual optical states with jointly supported pressure are examined.',
                    'represents_coating_pressure_under_equilibrium_calibration':True,
                    'scene_calibration_sha256':calibrated_by.input_hash,'timeline_admitted_pixels':int(np.count_nonzero(flags==0)),
                    'original_pressure_tap_series':[datum.public() for datum in source],
                    'original_pressure_step_records':pair_data,'native_station_trace':trace})


def _arrival_times(report):
    limits = report['actual_pressure_step_bracket_s']
    total = float(report['raw_true_pressure_plateaus_kpa'][1]-report['raw_true_pressure_plateaus_kpa'][0])
    source = report['per_state_raw_gauge_and_optical_data']
    return (sum(limits)/2),total,source


def repeat_temporal(a,b,options):
    if a.info['field_id']!=b.info['field_id'] or a.shape!=b.shape or a.info['film_id']!=b.info['film_id']:
        raise InputError('A repeat temporal chamber result needs the same declared physical field, grid and coating batch.')
    first = time_response.measure(a,options)
    next_options = {key:value for key,value in options.items() if key not in ('withhold_state','state')}
    later = time_response.measure(b,next_options)
    epoch,amplitude,near = _arrival_times(first.summary)
    found,repeat_amplitude,far = _arrival_times(later.summary)
    amplitude_guard = float_value(options.get('repeat_true_step_tolerance_kpa',1.8),'Maximum independently gauged step mismatch',.03,50.)
    consistent = abs(amplitude-repeat_amplitude)<=amplitude_guard
    shift = found-epoch
    difference = later.lag_s-first.lag_s
    true_match = (first.flags|later.flags)==0
    allowed = float_value(options.get('repeat_lag_difference_s',.095),'Allowed empirical coating response difference',.00001,10.)
    if consistent:
        altered = true_match&(np.abs(difference)>allowed)
    else:
        altered = np.zeros(a.shape,dtype=bool)
    observed = np.select((true_match&consistent&~altered,altered,true_match&(not consistent),(first.flags==0)&~true_match),(1,2,3,4),default=0)
    flags = first.flags|later.flags
    mark(flags,true_match&(not consistent),Reason.INCONSISTENT_CONTACT)
    x,y = points(options.get('point',first.summary['native_station_column_row']),a.shape)
    return first,later,difference,observed,flags,{
            'independently_measured_pressure_steps_kpa':[amplitude,repeat_amplitude],
            'difference_of_measured_temporal_bracket_centres_s':shift,'repeat_true_pressure_steps_match':consistent,
            'actual_independently_confirmed_lag_change_pixels':int(altered.sum()),'actual_lag_change_limit_seconds':allowed,
            'native_station':{'coordinates':[x,y],'first_lag_s':float(first.lag_s[y,x]) if first.flags[y,x]==0 else None,
                 'second_lag_s':float(later.lag_s[y,x]) if later.flags[y,x]==0 else None,
                 'observed_conditional_lag_delta_s':float(difference[y,x]) if flags[y,x]==0 else None,'classification':int(observed[y,x])},
            'repeat_original_source_records':{'first':near,'return':far},
            'comparison_status_codes':{'0':'No common optical fit','1':'Independent coating lag agrees','2':'Coating lag changed',
                                       '3':'Actual tap amplitudes differ','4':'No optical return'}}
