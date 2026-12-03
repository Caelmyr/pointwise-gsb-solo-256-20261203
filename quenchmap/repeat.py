"""Pressure and composition changes tied to independently acquired chamber returns."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from . import pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, points


@dataclass(frozen=True)
class Compared:
    first: object
    subsequent: object
    difference: np.ndarray
    partial_difference: np.ndarray
    thermal_difference: np.ndarray
    total_flags: np.ndarray
    partial_flags: np.ndarray
    temp_flags: np.ndarray
    codes: np.ndarray
    report: dict


def physical_reconcile(initial, returned, options):
    if initial.info['field_id']!=returned.info['field_id'] or initial.info['film_id']!=returned.info['film_id']:
        raise InputError('Use a separately photographed acquisition of the same native chamber datum and film batch.')
    if initial.shape!=returned.shape or abs(initial.sensor['pixel_pitch_mm']-returned.sensor['pixel_pitch_mm'])>1e-8:
        raise InputError('The chamber returns must have the same independently declared native film grid.')
    before = pressure.measurement(initial,options)
    next_opts = dict(options)
    next_opts.pop('state',None)
    next_opts.pop('withhold_state',None)
    if options.get('repeat_state') is not None:
        next_opts['state'] = options['repeat_state']
    after = pressure.measurement(returned,next_opts)
    extent = Box.parse(options.get('roi'),initial.shape)
    active = extent.mask(initial.shape)
    delta = after.absolute_kpa-before.absolute_kpa
    delta_o = after.oxygen_kpa-before.oxygen_kpa
    delta_t = after.thermal_input-before.thermal_input
    same = active&before.valid&after.valid
    same_oxygen = active&before.partial_valid&after.partial_valid
    same_temp = active&before.environment.temperature.valid&after.environment.temperature.valid
    before_only = active&before.valid&~after.valid
    after_only = active&~before.valid&after.valid
    minimum = float_value(options.get('repeat_pressure_tolerance_kpa',2.5),'Independently confirmed pressure difference',.08,60.)
    sigma = float_value(options.get('repeat_uncertainty_factor',2.),'Independent pressure uncertainty multiple',.0,5.)
    margin = np.maximum(minimum,sigma*np.hypot(before.total_sd,after.total_sd))
    changed = same&(np.abs(delta)>margin)
    codes = np.select((same&~changed,changed,before_only,after_only,same_oxygen&~same),(1,2,3,4,5),default=0)
    full = before.flags|after.flags
    partial = before.partial_flags|after.partial_flags
    temperature = before.environment.temperature.flags|after.environment.temperature.flags
    for flags in (full,partial,temperature):
        mark(flags,~active,Reason.OUTSIDE_REGION)
    _,groups = label(changed)
    x,y = points(options.get('point',[(extent.left+extent.right)//2,(extent.top+extent.bottom)//2]),initial.shape)
    facts = {'input_pressure_fields_refit_independently':True,'native_chamber_grid':initial.info['field_id'],
             'same_original_datum_assumed_from_measured_manifest':True,
             'common_qualified_pressure_pixels':int(same.sum()),'common_partial_pressure_pixels':int(same_oxygen.sum()),
             'common_temperature_pixels':int(same_temp.sum()),'pressure_changed_pixels':int(changed.sum()),'changed_regions':groups,
             'missing_at_repeat_pixels':int(before_only.sum()),'available_only_at_return_pixels':int(after_only.sum()),
             'independent_pressure_difference_limit_kpa':minimum,'first_calibration_summary':before.public(active),
             'independent_repeat_summary':after.public(active),
             'pressure_return_class_codes':{'0':'No original pressure basis','1':'Confirmed pressure','2':'Measured pressure changed',
                                            '3':'Missing return','4':'Only independent return','5':'Oxygen partial pressure only'},
             'native_station':{'first':before.at(x,y),'independent':after.at(x,y),
                  'accepted_absolute_difference_kpa':float(delta[y,x]) if same[y,x] else None,'physical_conclusion':int(codes[y,x])}}
    return Compared(before,after,delta,delta_o,delta_t,full,partial,temperature,codes,facts)


def decomposition_by_sensor(initial,returned,options):
    checked = physical_reconcile(initial,returned,options)
    a,b = checked.first,checked.subsequent
    confirmed = checked.total_flags==0
    x0 = a.oxygen_fraction
    x1 = b.oxygen_fraction
    p0 = a.absolute_kpa
    p1 = b.absolute_kpa
    pressure_response = .5*(x0+x1)*(p1-p0)
    molar_response = .5*(p0+p1)*(x1-x0)
    closed = pressure_response+molar_response
    both = pressure_response*molar_response<0
    transition = np.abs(checked.partial_difference)>float_value(options.get('minimum_resolved_partial_change_kpa',.25),
                           'Independently observed oxygen partial pressure change',.005,25.)
    limits = float_value(options.get('dominant_pressure_fraction',.7),'Fraction required to call a cause dominant',.5,.99)
    denom = np.abs(pressure_response)+np.abs(molar_response)
    mass = np.divide(np.abs(pressure_response),denom,out=np.zeros(a.flags.shape),where=denom>1e-9)
    code = np.select((confirmed&transition&(mass>=limits),confirmed&transition&(mass<=1-limits),confirmed&~transition&both,confirmed&transition),
                     (1,2,3,4),default=0)
    x,y = points(options.get('point',[initial.shape[1]//2,initial.shape[0]//2]),initial.shape)
    check = confirmed[y,x]
    return pressure_response,molar_response,closed,code,checked.total_flags,{
        'independent_total_pressure_and_oxygen_support':int(confirmed.sum()),
        'cancelling_true_pressure_and_fraction_changes':int(np.count_nonzero(code==3)),
        'physical_actual_identity':'Delta oxygen pressure equals mean oxygen fraction times Delta absolute pressure + mean absolute pressure times Delta oxygen fraction.',
        'derived_terms_are_not_a_second_pressure_measurement':True,
        'causal_category_is_arithmetic_not_chemical':True,
        'distinct_codes':{'0':'Not categorized','1':'Pressure term dominates','2':'Oxygen fraction term dominates',
                          '3':'Terms oppose, measured oxygen partial nearly unchanged','4':'Mixed terms'},
        'native_station':{'pixel':[x,y],'total_pressure_term_kpa':float(pressure_response[y,x]) if check else None,
                         'oxygen_fraction_term_kpa':float(molar_response[y,x]) if check else None,
                         'observed_absolute_pressure_delta_kpa':float(checked.difference[y,x]) if check else None,
                         'reconstructed_partial_pressure_delta_kpa':float(closed[y,x]) if check else None,
                         'original_sensor_support':bool(check)}}
