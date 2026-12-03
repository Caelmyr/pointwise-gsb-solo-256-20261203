"""Native clock and co-observation checks on independent chamber sensor families."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from . import environment
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


def _state_time_rows(capture,options):
    if 'time_window_s' not in options:
        return capture.states
    window = options['time_window_s']
    if not isinstance(window,list) or len(window)!=2:
        raise InputError('Supply the independently measured physical window as start and stop seconds.')
    start = float_value(window[0],'Physical observation window start in seconds',0.,1e8)
    stop = float_value(window[1],'Physical observation window stop in seconds',start,1e8)
    timeline = tuple(row for row in capture.states if start<=row.time_s<=stop)
    if not timeline:
        raise InputError('No actual original optical state falls inside the selected time window.')
    return timeline


@dataclass(frozen=True)
class SourceCoverage:
    thermal: np.ndarray
    oxygen: np.ndarray
    common: np.ndarray
    latest: np.ndarray
    gap: np.ndarray
    flags: np.ndarray
    summary: dict


def _unresolved_gap(times,common):
    span = times[-1]-times[0]
    size = common.shape[1:]
    seen = np.where(common,times[:,None,None],-np.inf)
    previous = np.full(size,times[0])
    observed = np.zeros(size,dtype=bool)
    max_gap = np.zeros(size)
    for i,past in enumerate(seen):
        known = np.isfinite(past)
        max_gap = np.maximum(max_gap,np.where(known,past-previous,0.))
        previous = np.where(known,past,previous)
        observed |= known
    max_gap = np.maximum(max_gap,times[-1]-previous)
    return np.where(observed,max_gap,span),np.where(observed,previous,np.nan)


def _pressure_clock(capture,state,sync):
    tapes = environment.physical_taps(capture,states=(state.key,))
    return [{'measurement':gauge.public(),'clock_diff_s':gauge.time_s-state.time_s,
             'valid_simultaneous':abs(gauge.time_s-state.time_s)<=sync} for gauge in tapes]


def joint_clock_support(capture,options):
    states = _state_time_rows(capture,options)
    if len(states)>60:
        raise InputError('Select up to sixty actually recorded chamber states.')
    metadata = [environment.at_state(capture,options,row.key) for row in states]
    times = np.asarray([one.time_s for one in states])
    temp = np.stack([row.temperature.valid for row in metadata])
    air = np.stack([row.oxygen.valid for row in metadata])
    both = temp & air
    gap,latest = _unresolved_gap(times,both)
    local = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~local,Reason.OUTSIDE_REGION)
    n = both.sum(axis=0)
    minimum = int_value(options.get('minimum_joint_chamber_states',min(3,len(states))),'Minimum independently observed joint chamber states',1,60)
    size = float_value(options.get('maximum_joint_sensor_empty_span_s',max(1.,float(times[-1]-times[0]))),
                                'Maximum time between independently usable sensor readings',.000001,1e8)
    admitted = local&(n>=minimum)&(gap<=size)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    cycle_t = float_value(options.get('maximum_gauge_sync_gap_s',.034),'Maximum gauge separation from camera time',1e-7,10.)
    return SourceCoverage(temp.sum(axis=0),air.sum(axis=0),n,latest,gap,flags,{
        'temperature_and_oxygen_frames_are_originals':True,'actual_clock_source_id':capture.info['reference_clock'],
        'absolute_optical_measurement_is_not_inferred_from_sensor_only':True,
        'selected_time_window_s':[float(times[0]),float(times[-1])], 'maximum_sensor_empty_span_s':size,
        'joint_sensor_state_supported_pixels':int(admitted.sum()),'original_gauge_timestamp_allowance_s':cycle_t,
        'acquired_state_rows':[row.public() for row in states],
        'native_station':{'coordinates':[x,y],'actual_joint_sensor_state_count':int(n[y,x]),'maximum_relative_on_clock_gap_s':float(gap[y,x]),
           'separate_thermal_reads':[one.temperature.read(x,y) for one in metadata],
           'separate_oxygen_reads':[one.oxygen.read(x,y) for one in metadata],
           'independent_actual_tap_times':[{'state':one.key,'gauges':_pressure_clock(capture,one,cycle_t)} for one in states]}})


def _draw_joint_state(capture, state, options):
    confirmed = environment.at_state(capture,options,state)
    thermal = confirmed.temperature
    oxygen = confirmed.oxygen
    both = thermal.valid & oxygen.valid
    count = np.select((both,thermal.valid&~oxygen.valid,~thermal.valid&oxygen.valid),(3,1,2),default=0)
    return confirmed, count


def sensor_repeat(initial,returned,options):
    if initial.info['field_id']!=returned.info['field_id'] or initial.shape!=returned.shape:
        raise InputError('Separate sensor return requires the same declared physically observed chamber grid.')
    state_a = options.get('state')
    state_b = options.get('repeat_state')
    one,code0 = _draw_joint_state(initial,state_a,options)
    two,code1 = _draw_joint_state(returned,state_b,options)
    observed_temperature = one.temperature.valid & two.temperature.valid
    observed_gas = one.oxygen.valid & two.oxygen.valid
    thermal = two.temperature.values-one.temperature.values
    gas = two.oxygen.values-one.oxygen.values
    low_temp = float_value(options.get('isothermal_gap_limit_c',.75),'Actual temperature repeat comparison in Celsius',.005,45.)
    low_oxy = float_value(options.get('isomix_oxygen_limit',.004),'Actual composition repeat comparison',.00002,.4)
    code = np.select((observed_temperature & observed_gas & (np.abs(thermal)<=low_temp) & (np.abs(gas)<=low_oxy),
                      observed_temperature & observed_gas, observed_temperature&~observed_gas,observed_gas&~observed_temperature),
                     (1,2,3,4),default=0)
    area = Box.parse(options.get('roi'),initial.shape).mask(initial.shape)
    flagged_therm = one.temperature.flags | two.temperature.flags
    flagged_gas = one.oxygen.flags | two.oxygen.flags
    for flags in (flagged_therm,flagged_gas):
        mark(flags,~area,Reason.OUTSIDE_REGION)
    x,y = points(options.get('point',[initial.shape[1]//2,initial.shape[0]//2]),initial.shape)
    return thermal,gas,code,flagged_therm,flagged_gas,{'separate_receipts':[one.public(),two.public()],
        'same_known_chamber_environment_pixels':int(np.count_nonzero((code==1)&area)),
        'uncorrected_thermometer_difference_c':low_temp,'allowed_gas_composition_difference':low_oxy,
        'native_station':{'first_temperature':one.temperature.read(x,y),'repeat_temperature':two.temperature.read(x,y),
                          'first_oxygen':one.oxygen.read(x,y),'repeat_oxygen':two.oxygen.read(x,y),'comparison_class':int(code[y,x])},
        'original_maps_are_not_a_fluorescence_temperature_proxy':True}
