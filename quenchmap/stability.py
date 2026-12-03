"""Check photometric stability and physically comparable film responses across visits."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from . import colour, detector, environment, pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Stability:
    gating_signal_ratio: np.ndarray
    colour_response_ratio: np.ndarray
    reference_colour_ratio: np.ndarray
    measured_pressure_delta: np.ndarray
    gas_ratio_delta: np.ndarray
    state: np.ndarray
    flags: np.ndarray
    report: dict


def _same_grid(initial, revisit):
    if initial.input_hash==revisit.input_hash:
        raise InputError('Choose a truly independent photographed reference visit for coating stability.')
    if (initial.shape!=revisit.shape or initial.info['field_id']!=revisit.info['field_id'] or
        initial.info['film_id']!=revisit.info['film_id'] or
        initial.sensor['pixel_pitch_mm']!=revisit.sensor['pixel_pitch_mm']):
        raise InputError('A coating stability comparison uses the same physical field and film batch on an equally sampled grid.')


def _sensor_options(options,repeat):
    selected = dict(options)
    selected.pop('withhold_state',None)
    if repeat:
        selected.pop('state',None)
        if 'repeat_state' in options:
            selected['state'] = options['repeat_state']
    return selected


def compare_originals(initial,revisit,options):
    _same_grid(initial,revisit)
    final = _sensor_options(options,True)
    a = pressure.measurement(initial,_sensor_options(options,False),method='lifetime')
    b = pressure.measurement(revisit,final,method='lifetime')
    a_colour = colour.read(initial,detector.calibrate(initial,options),options,state=a.environment.state.key)
    b_colour = colour.read(revisit,detector.calibrate(revisit,options),final,state=b.environment.state.key)
    flags = a.flags|b.flags|a_colour.flags|b_colour.flags
    region = Box.parse(options.get('roi'),initial.shape).mask(initial.shape)
    mark(flags,~region,Reason.OUTSIDE_REGION)
    valid = flags==0
    light_ratio = np.divide(b.response.derived.amplitude,a.response.derived.amplitude,out=np.zeros(initial.shape),where=valid)
    red_ratio = np.divide(b_colour.response,a_colour.response,out=np.zeros(initial.shape),where=valid)
    ref_ratio = np.divide(b_colour.reference,a_colour.reference,out=np.zeros(initial.shape),where=valid)
    partial = b.oxygen_fraction-a.oxygen_fraction
    diff = b.absolute_kpa-a.absolute_kpa
    delta_t = b.thermal_input-a.thermal_input
    temp = float_value(options.get('stable_temperature_limit_c',1.1),'For intensity comparison, maximum true film temperature change',.02,20.)
    mix = float_value(options.get('stable_oxygen_fraction_limit',.008),'For intensity comparison, maximum true oxygen fraction change',.0001,.3)
    equal = float_value(options.get('stable_pressure_limit_kpa',2.8),'Nominal repeat pressure change limit',.08,30.)
    drift = float_value(options.get('allowed_photometric_retention_loss',.1),'Significant observed optical gain loss',.01,.95)
    p_stable = np.abs(diff)<=np.maximum(equal,2.6*np.hypot(a.total_sd,b.total_sd))
    t_stable = np.abs(delta_t)<=temp
    mix_stable = np.abs(partial)<=mix
    unchanged = valid&p_stable&t_stable&mix_stable
    change = unchanged&(light_ratio<1.-drift)&(red_ratio<1.-drift)
    stamp = np.select((unchanged&~change,change,valid&~p_stable,valid&p_stable&(~t_stable|~mix_stable)),(1,2,3,4),default=0)
    _,groups = label(change)
    x,y = points(options.get('point',[initial.shape[1]//2,initial.shape[0]//2]),initial.shape)
    evidence = {'comparison_status_supported_pixels':int(unchanged.sum()),'material_signal_loss_with_pressure_fixed_pixels':int(change.sum()),
                'connected_measured_signal_loss_regions':int(groups),'temperature_limit_c':temp,'oxygen_fraction_limit':mix,
                'conditional_pressure_stability_limit_kpa':equal,'fractional_amplitude_loss_threshold':drift,
                'original_excitation_doses':[a.environment.state.independent_dose,b.environment.state.independent_dose],
                'optical_threshold_is_not_pressure_change':True,
                'diagnostic_classes':{'0':'Insufficient observed comparison','1':'Physically comparable and no simultaneous signal decline',
                                      '2':'Same pressure, lower brightness','3':'Physical pressure changed','4':'Physical comparison conditions changed'},
                'native_station':{'first':a.at(x,y),'returned':b.at(x,y),'normalization_status':int(stamp[y,x]),
                         'observed_gate_amplitude_ratio':float(light_ratio[y,x]) if valid[y,x] else None,
                         'observed_red_input_ratio':float(red_ratio[y,x]) if valid[y,x] else None,
                         'observed_reference_input_ratio':float(ref_ratio[y,x]) if valid[y,x] else None}}
    return Stability(light_ratio,red_ratio,ref_ratio,diff,partial,stamp,flags,evidence)


def _condition_roi(capture,options,default_gauge=None):
    if options.get('roi'):
        return Box.parse(options['roi'],capture.shape).mask(capture.shape)
    if default_gauge is None:
        return np.ones(capture.shape,dtype=bool)
    x,y = default_gauge.pixel
    radius = int_value(options.get('monitored_mixture_radius_px',5),'Native monitor region radius',1,24)
    row,col = np.indices(capture.shape)
    return (row-y)**2+(col-x)**2<=radius**2


def dye_response_over_dose(capture,options,reference=None):
    anchor = environment.physical_taps(capture,{'monitor'})
    if not anchor:
        raise InputError('Dose comparison needs an actual independently monitored chamber aperture.')
    chosen = options.get('dose_reference_state')
    first = next((tap for tap in anchor if tap.state==chosen),anchor[0])
    if chosen is not None and first.state!=chosen:
        raise InputError('The selected reference state lacks a physical pressure monitor.')
    declared = [tap for tap in anchor if tap.name==first.name and tap.pixel==first.pixel]
    if len(declared)<4:
        raise InputError('The acquisition does not contain a suitably repeated pressure monitor and optical dose schedule.')
    tolerance = float_value(options.get('dose_audit_pressure_tolerance_kpa',2.5),'Actual pressure held while comparing dose',.05,30.)
    meter = float_value(options.get('maximum_gauge_sync_gap_s',.034),'Independent gauge clock offset',1e-7,10.)
    chamber = _condition_roi(capture,options,first)
    state_names = [tap.state for tap in declared if abs(tap.pressure_kpa-first.pressure_kpa)<=tolerance
                   and environment.timestamp_link(capture,tap,meter)]
    if len(state_names)<3:
        raise InputError('At least three actual same-pressure original states are needed to audit dose stability.')
    dark = detector.calibrate(capture,options)
    rows = []
    for key in state_names:
        reference_band = colour.read(capture,dark,options,state=key)
        simultaneous = chamber&reference_band.valid
        _,entry = capture.state(key)
        use = any(simultaneous.ravel())
        pressure_tap = next(item for item in declared if item.state==key)
        rows.append({'original_state':entry.public(),'actual_gauge_kpa':pressure_tap.pressure_kpa,
                     'normalized_red_at_same_pressure':float(np.median(reference_band.response[simultaneous])) if use else None,
                     'normalized_reference_at_same_pressure':float(np.median(reference_band.reference[simultaneous])) if use else None,
                     'same_original_detector_pixels':int(simultaneous.sum())})
    useful = [row for row in rows if row['same_original_detector_pixels']>=8]
    if len(useful)<3:
        raise InputError('The native pressure series has too few jointly observed optical detector readings.')
    base = useful[0]['normalized_red_at_same_pressure']
    first_standard = useful[0]['normalized_reference_at_same_pressure']
    for row in useful:
        row['red_relative_to_first_normalized_original'] = row['normalized_red_at_same_pressure']/base
        row['reference_relative_to_first_normalized_original'] = row['normalized_reference_at_same_pressure']/first_standard
    return {'same_physical_pressure_gauge':first.public(),'normalized_raw_optical_dose_ledger':useful,
            'actual_distinct_pressure_matched_states':len(useful),'selected_native_monitored_pixels':int(chamber.sum()),
            'largest_corrected_red_excursion':max(abs(row['red_relative_to_first_normalized_original']-1) for row in useful),
            'largest_corrected_reference_excursion':max(abs(row['reference_relative_to_first_normalized_original']-1) for row in useful)}
