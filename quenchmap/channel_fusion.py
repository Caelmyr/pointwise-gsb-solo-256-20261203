"""Compare and combine supported pressure channels with explicitly common sensor terms."""

from dataclasses import dataclass

import numpy as np

from . import pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, points


@dataclass(frozen=True)
class Agreement:
    pressure: np.ndarray
    pressure_sd: np.ndarray
    overlap_low: np.ndarray
    overlap_high: np.ndarray
    colour_weight: np.ndarray
    common_sensor_sd: np.ndarray
    flags: np.ndarray
    codes: np.ndarray
    report: dict


def _thermo_sensitivity(measured):
    model = measured.model
    independent = measured.environment.temperature.values
    part = measured.oxygen_kpa
    slope = model.slope(independent)
    denominator = slope*measured.oxygen_fraction
    numerator = -(model.coefficients[1]+model.coefficients[3]*part)
    return np.divide(numerator,denominator,out=np.zeros(numerator.shape),where=measured.valid&(denominator>0))


def _fraction_sensitivity(measured):
    return np.divide(-measured.absolute_kpa,measured.oxygen_fraction,out=np.zeros(measured.flags.shape),where=measured.valid)


def _raw_response_term(measured):
    denominator = measured.model.slope(measured.thermal_input)*measured.oxygen_fraction
    response = measured.response
    return np.divide(response.sd,denominator,out=np.zeros(measured.flags.shape),where=measured.valid&(denominator>1e-10))


def _joint_uncertainty(a,b,sensor):
    t = sensor['temperature_sd_c']
    alpha = sensor['oxygen_sd']
    dta,dtb = _thermo_sensitivity(a),_thermo_sensitivity(b)
    dxa,dxb = _fraction_sensitivity(a),_fraction_sensitivity(b)
    direct0,direct1 = _raw_response_term(a),_raw_response_term(b)
    conditional = dta*dtb*t**2+dxa*dxb*alpha**2
    raw = np.sqrt(np.maximum(dta*dtb,0.)*t**2 + np.maximum(dxa*dxb,0.)*alpha**2)
    return conditional,raw,direct0,direct1


def _range_intersection(a,b,uncertainty):
    lower = np.maximum(a.absolute_kpa-uncertainty*a.total_sd,b.absolute_kpa-uncertainty*b.total_sd)
    upper = np.minimum(a.absolute_kpa+uncertainty*a.total_sd,b.absolute_kpa+uncertainty*b.total_sd)
    return np.maximum(lower,0.),upper


def _compatible_weights(v0,v1,cov,valid):
    equivalent = np.minimum(np.sqrt(np.maximum(v0*v1,0.))*.999,cov)
    relative = v0+v1-2*equivalent
    blend = np.divide(v0-equivalent,relative,out=np.zeros(v0.shape),where=valid&(relative>1e-12))
    blend = np.clip(blend,0.,1.)
    carried = (1-blend)**2*v0+blend**2*v1+2*blend*(1-blend)*equivalent
    return blend,np.sqrt(np.maximum(carried,0.)),relative


def combine(capture,options,other=None):
    life,colour,displayed_change,_,common,context = pressure.compare_colour(capture,options,other)
    k = float_value(options.get('optical_overlap_sigma',2.1),'Original pressure intersection uncertainty multiple',.5,7.)
    covariance,error,subject0,subject1 = _joint_uncertainty(life,colour,capture.sensor)
    low,high = _range_intersection(life,colour,k)
    blend,sigma,common_difference = _compatible_weights(life.total_sd**2,colour.total_sd**2,covariance,common)
    absolute = (1-blend)*life.absolute_kpa+blend*colour.absolute_kpa
    maximum = float_value(options.get('minimum_channel_difference_floor_kpa',.5),'Minimum physically useful pressure agreement scale',.001,30.)
    compatibility = common&(high>=low)&(np.abs(displayed_change)<=np.maximum(maximum,k*np.sqrt(np.maximum(common_difference,0.))))
    when = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = life.flags|colour.flags
    mark(flags,~when,Reason.OUTSIDE_REGION)
    mark(flags,common&~compatibility,Reason.INCONSISTENT_CONTACT)
    codes = np.select((compatibility,common&~compatibility,life.valid&~colour.valid&when,colour.valid&~life.valid&when),
                      (1,2,3,4),default=0)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    details = {'paired_independent_optical_channel_agreement_pixels':int(compatibility.sum()),
               'paired_disagreement_pixels':int(np.count_nonzero(common&~compatibility)),
               'common_thermometer_and_oxygen_observation_covariance_modeled':True,
               'light_fit_standard_uncertainty_assumed_independent':True,'test_uncertainty_sigma_multiplier':k,
               'separate_original_support_context':context,
               'native_station':{'coordinates':[x,y],'gated_pressure_original':life.at(x,y),'colour_pressure_original':colour.at(x,y),
                    'combined_kpa':float(absolute[y,x]) if compatibility[y,x] else None,
                    'combined_sigma_kpa':float(sigma[y,x]) if compatibility[y,x] else None,'direct_independent_optical_sd_kpa':[
                        float(subject0[y,x]) if life.valid[y,x] else None,float(subject1[y,x]) if colour.valid[y,x] else None],
                    'shared_sensor_pressure_sigma_kpa':float(error[y,x]) if common[y,x] else None,
                    'native_result_code':int(codes[y,x])},
               'codes':{'0':'No joint pressure report','1':'Co-observed pressure agreement','2':'Independent optic responses differ',
                        '3':'Only gated response supported','4':'Only colour response supported'}}
    return Agreement(absolute,sigma,low,high,blend,error,flags,codes,details)


def discordance_sources(capture,options,other=None):
    life,colour,difference,_,shared,description = pressure.compare_colour(capture,options,other)
    cov,correlated,ind0,ind1 = _joint_uncertainty(life,colour,capture.sensor)
    adjusted = np.sqrt(np.maximum(life.total_sd**2+colour.total_sd**2-2*cov,.005**2))
    trace = difference/adjusted
    first = np.maximum(life.total_sd**2-ind0**2,0.)
    second = np.maximum(colour.total_sd**2-ind1**2,0.)
    flags = life.flags|colour.flags
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    q = float_value(options.get('clear_channel_inconsistency_sigma',3.8),'Meaningful residual channel discrepancy in sigma',.5,20.)
    fail = shared&(np.abs(trace)>q)
    return trace,correlated,np.sqrt(first),np.sqrt(second),flags,{
        'physically_comparable_nominal_total_pressure_pixels':int(shared.sum()),'conditional_threshold_sigma':q,
        'raw_channel_comparison_pressure_difference_definite':int(fail.sum()),
        'no_pressure_map_substitution':True,'shared_original_pressure_receipt':description,
        'disagreement_includes_each_optical_response_but_removes_common_sensor_perturbation':True}
