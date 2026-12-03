"""Compare physical pressure calibration forms at truly untrained chamber gauges."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from . import calibration, pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


def design(temperature,oxy,kind):
    matrix = calibration.basis(temperature,oxy)
    if kind=='baseline':
        return matrix
    oxygen = np.broadcast_to(np.asarray(oxy),matrix.shape[:-1])
    return np.concatenate((matrix,oxygen[...,None]**2),axis=-1)


@dataclass(frozen=True)
class Model:
    kind: str
    coefficients: np.ndarray
    covariance: np.ndarray
    t_domain: tuple
    oxygen_domain: tuple
    training_error: float
    condition: float
    physical_derivatives: tuple

    def values(self,temp,oxygen):
        return design(temp,oxygen,self.kind)@self.coefficients

    def derivative(self,temp,oxygen):
        slope = self.coefficients[2]+(np.asarray(temp)-calibration.REFERENCE_TEMPERATURE_C)*self.coefficients[3]
        if self.kind=='curved':
            slope = slope+2*np.asarray(oxygen)*self.coefficients[4]
        return slope

    def public(self):
        return {'basis':self.kind,'coefficients':self.coefficients.tolist(),'covariance':self.covariance.tolist(),
                'sorted_temperature_domain_c':list(self.t_domain),'sorted_oxygen_pressure_domain_kpa':list(self.oxygen_domain),
                'maximum_training_residual':self.training_error,'conditional_number':self.condition,
                'original_monotone_derivative_bounds':list(self.physical_derivatives)}


def determine(source,kind):
    temp = np.array([row.temperature for row in source])
    oxygen = np.array([row.partial_pressure for row in source])
    y = np.array([row.optical for row in source])
    noise = np.array([row.optical_sd for row in source])
    a = design(temp,oxygen,kind)
    if len(source)<=a.shape[-1]:
        raise InputError('The pressure standard fit has too few real references for this model.')
    scale = np.sqrt(np.mean(a*a,axis=0))
    if (scale<1e-10).any():
        raise InputError('The pressure calibration references fail to span the physical temperature and oxygen terms.')
    hard = 1./np.maximum(noise,1e-6)
    diverse = np.ones(len(y))
    for _ in range(4):
        fit_weight = np.sqrt(diverse)*hard
        matrix = a/scale*fit_weight[:,None]
        eigen = np.linalg.svd(matrix,compute_uv=False)
        if eigen[-1]<=eigen[0]*1e-6:
            raise InputError('The pressure gauge design does not reliably identify the required model.')
        coeff = np.linalg.lstsq(matrix,y*fit_weight,rcond=None)[0]/scale
        raw_residual = a@coeff-y
        diverse = np.minimum(1.,2.75/np.maximum(np.abs(raw_residual*hard),1e-10))
    covariance = np.linalg.pinv((a.T*fit_weight**2)@a)
    t_span = float(temp.min()),float(temp.max())
    p_span = float(oxygen.min()),float(oxygen.max())
    slopes = [float(coeff[2]+(t-calibration.REFERENCE_TEMPERATURE_C)*coeff[3]+2*p*(coeff[4] if kind=='curved' else 0.))
              for t in t_span for p in p_span]
    if min(slopes)<=1e-9:
        raise InputError('With these original references the proposed alternative fails the monotonic oxygen-quenched response.')
    return Model(kind,coeff,covariance,t_span,p_span,float(np.max(np.abs(raw_residual))),float(eigen[0]/eigen[-1]),(min(slopes),max(slopes)))


def predict_partial(model, observed, temp, limit):
    value = float(observed)
    t = float(temp)
    low,high = model.oxygen_domain
    if not model.t_domain[0]-limit<=t<=model.t_domain[1]+limit:
        return None
    low = max(0.,low-limit)
    high = high+limit
    def compare(x):
        return float(model.values(t,x))-value
    if compare(low)>0 or compare(high)<0:
        return None
    return float(brentq(compare,low,high))


def held_standards(capture,options):
    name = pressure.accepted_method(options)
    observations,missing = calibration.observations(capture,options,name)
    withheld_name = options.get('withhold_state')
    base = tuple(obs for obs in observations if obs.tap.role=='training' and obs.tap.state!=withheld_name)
    verification = tuple(obs for obs in observations if obs.tap.role=='witness' or obs.tap.state==withheld_name)
    if not verification:
        raise InputError('Select independently held actual pressure-gauge rows to compare these two fits.')
    p_fitting = determine(base,'baseline')
    quadratic = None
    reason = None
    try:
        quadratic = determine(base,'curved')
    except InputError as error:
        reason = str(error)
    return p_fitting,quadratic,verification,missing,reason


def _held_rows(fitted,reference,margin):
    rows = []
    for datum in reference:
        actual = datum.tap.pressure_kpa
        estimate = predict_partial(fitted,datum.optical,datum.temperature,margin)
        pressure_found = estimate/datum.oxygen_fraction if estimate is not None and datum.oxygen_fraction>.005 else None
        error = pressure_found-actual if pressure_found is not None else None
        rows.append(datum.public()|{'rederived_oxygen_partial_kpa':estimate,'rederived_absolute_pressure_kpa':pressure_found,
                                   'physical_absolute_pressure_error_kpa':error,'training_state_used_in_this_fit':False})
    return rows


def _complete_rms(rows):
    if not all(one['physical_absolute_pressure_error_kpa'] is not None for one in rows):
        return None
    return float(np.sqrt(np.mean([one['physical_absolute_pressure_error_kpa']**2 for one in rows])))


def independent_model_check(capture,options):
    selected,alternative,verification,missing,explanation = held_standards(capture,options)
    allowance = float_value(options.get('gauge_model_comparison_margin',1.),'Original reference comparison margin',0.,8.)
    straight = _held_rows(selected,verification,allowance)
    curve = _held_rows(alternative,verification,allowance) if alternative is not None else []
    linear_rms = _complete_rms(straight)
    curved_rms = _complete_rms(curve) if curve else None
    return selected,alternative,{'calibrated_against_actual_temperature_and_oxygen_pressure':True,
                                 'separate_pressure_verification_rows_linear':straight,'separate_pressure_verification_rows_curved':curve,
                                 'independent_linear_rms_kpa':linear_rms,'independent_curved_rms_kpa':curved_rms,
                                 'unavailable_curved_model_reason':explanation,'missing_original_gauges':list(missing),
                                 'output_does_not_reassign_measurement_coefficients':True,
                                 'ordinary_linear_receipt':selected.public(),
                                 'candidate_curvature_receipt':alternative.public() if alternative is not None else None}


def _inverse_grid(fit, values, thermal, known):
    low,high = fit.oxygen_domain
    floor = np.full(thermal.shape,low)
    ceil = np.full(thermal.shape,high)
    qualified = known&(thermal>=fit.t_domain[0])&(thermal<=fit.t_domain[1])
    qualified &= (fit.values(thermal,floor)<=values)&(fit.values(thermal,ceil)>=values)
    for _ in range(25):
        middle = (floor+ceil)/2
        below = fit.values(thermal,middle)<values
        floor = np.where(below,middle,floor)
        ceil = np.where(below,ceil,middle)
    return (floor+ceil)/2,qualified


def spatial_models(capture,options,other=None):
    reference = pressure._donor(capture,other)
    one,two,description = independent_model_check(reference,options)
    measured = pressure.measurement(capture,options,reference)
    values = measured.response.values
    thermal = measured.thermal_input
    oxygen = measured.oxygen_fraction
    original = measured.response.valid&measured.environment.temperature.valid&measured.environment.oxygen.valid
    original &= oxygen>.006
    base,qualified_a = _inverse_grid(one,values,thermal,original)
    if two is None:
        upper = np.zeros(thermal.shape)
        qualified_b = np.zeros(thermal.shape,dtype=bool)
    else:
        upper,qualified_b = _inverse_grid(two,values,thermal,original)
    a = np.divide(base,oxygen,out=np.zeros(thermal.shape),where=qualified_a)
    b = np.divide(upper,oxygen,out=np.zeros(thermal.shape),where=qualified_b)
    together = qualified_a&qualified_b
    delta = a-b
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = np.zeros(thermal.shape,dtype=np.uint16)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    mark(flags,~together,Reason.PARTNER_MISSING)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    return a,b,delta,flags,description|{'pixels_admitted_by_both_models':int(np.count_nonzero((flags==0))),
                 'point_comparison':{'point':[x,y],'linear_model_pressure_kpa':float(a[y,x]) if qualified_a[y,x] else None,
                                    'curved_model_pressure_kpa':float(b[y,x]) if qualified_b[y,x] else None,
                                    'observed_original_and_certified_source_have_separate_roles':True}}
