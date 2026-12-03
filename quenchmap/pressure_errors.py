"""Expose the physical conditioning of pressure estimates at actual native pixels."""

from dataclasses import dataclass

import numpy as np

from . import pressure
from .geometry import Box
from .layers import Reason, mark
from .native import float_value, points


@dataclass(frozen=True)
class ErrorBudget:
    detector_noise: np.ndarray
    calibration_noise: np.ndarray
    thermometer_noise: np.ndarray
    oxygen_noise: np.ndarray
    pressure_sensitivity: np.ndarray
    primary_variance: np.ndarray
    flags: np.ndarray
    report: dict


def _detector_budget(estimate,sensor):
    model = estimate.model
    temperature = estimate.thermal_input
    composition = estimate.oxygen_fraction
    valid = estimate.valid
    gamma = model.slope(temperature)*composition
    output = estimate.response
    optical = np.divide(output.sd,gamma,out=np.zeros(temperature.shape),where=valid&(gamma>1e-10))
    independent_temperature = np.abs((model.coefficients[1]+model.coefficients[3]*estimate.oxygen_kpa)*sensor['temperature_sd_c'])
    thermal = np.divide(independent_temperature,gamma,out=np.zeros(temperature.shape),where=valid&(gamma>1e-10))
    pressure_component = np.divide(np.abs(estimate.absolute_kpa)*sensor['oxygen_sd'],composition,
                                   out=np.zeros(temperature.shape),where=valid)
    from_gauges = pressure._model_uncertainty(model,temperature,estimate.oxygen_kpa,model.covariance)
    calibration = np.divide(np.sqrt(from_gauges),gamma,out=np.zeros(temperature.shape),where=valid&(gamma>1e-10))
    return optical,calibration,thermal,pressure_component,gamma


def trace_budget(capture,options,other=None):
    measured = pressure.measurement(capture,options,other)
    physical = _detector_budget(measured,capture.sensor)
    flags = measured.flags.copy()
    in_region = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    mark(flags,~in_region,Reason.OUTSIDE_REGION)
    qualification = flags==0
    threshold = float_value(options.get('pressure_noise_target_kpa',1.5),'Conditional pressure noise target in kPa',.01,35.)
    stack = np.stack(physical[:4])
    top = np.argmax(stack,axis=0)+1
    component = np.where(qualification,top,0)
    where = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    x,y = where
    consistency = np.sqrt(np.sum(stack**2,axis=0))
    stable = qualification&(consistency<=threshold)
    labels = ('original detector response','independently gauged model','independent thermometer','independent oxygen fraction')
    data = [{'primary_error_source':name,'physically_qualified_native_pixels':int(np.count_nonzero(qualification&(top==index)))}
            for index,name in enumerate(labels,1)]
    closest = measured.at(x,y)
    if qualification[y,x]:
        closest['contributions_kpa_squared'] = {name:float(stack[index,y,x]**2) for index,name in enumerate(labels)}
        closest['conditional_combined_sigma_kpa'] = float(consistency[y,x])
        closest['dominant_component'] = labels[int(top[y,x])-1]
    return ErrorBudget(*physical,component,flags,{
        'uncertainty_target_kpa':threshold,'fits_requested_local_uncertainty_pixels':int(np.count_nonzero(stable)),
        'dominant_component_counts':data,'estimated_local_pressure_receipt':closest,
        'source_uncertainties_are_conditional_not_chamber_safety_constraints':True,
        'optical_responsivity_unit':'normalized optical measurement per kPa of total gas pressure',
        'independent_temperature_and_oxygen_variances_are_not_optical_noise':True})


def pressure_slope(capture,options,other=None):
    estimate = trace_budget(capture,options,other)
    signal = estimate.pressure_sensitivity
    keep = estimate.flags==0
    acceptable = float_value(options.get('minimum_useful_pressure_sensitivity',.00013),'Minimum conditional optical sensitivity per kPa',1e-9,3.)
    qualified = keep&(np.abs(signal)>=acceptable)
    if keep.any():
        quantiles = np.quantile(signal[keep],[.10,.50,.90]).tolist()
    else:
        quantiles = [None,None,None]
    return estimate, qualified,estimate.report|{'actual_optical_sensitivity_qualified_pixels':int(qualified.sum()),
               'minimum_usable_response_sensitivity':acceptable,'physically_reviewed_optical_quantiles':quantiles}
