"""Use independent physical pressure taps to audit temperature effects without circular fitting."""

from dataclasses import dataclass

import numpy as np

from . import calibration, detector, environment, pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class LocalThermalTest:
    measured: np.ndarray
    estimated: np.ndarray
    deviation: np.ndarray
    pressure_equivalent: np.ndarray
    transport_sigma: np.ndarray
    status: np.ndarray
    flags: np.ndarray
    report: dict


def _parameters(options):
    return {'radius':int_value(options.get('thermal_tap_radius_px',5),'Original pressure tap neighborhood radius',1,24),
            'minimum_pixels':int_value(options.get('thermal_tap_minimum_pixels',8),'Minimum jointly observed temperature pixels',3,200),
            'maximum_skew_s':float_value(options.get('maximum_gauge_sync_gap_s',.034),'Gauge time gap in original seconds',1e-7,10.),
            'minimum_thermal_slope':float_value(options.get('minimum_optical_thermal_slope',1e-5),'Minimum original positive temperature slope',1e-9,10.),
            'permitted_temperature_error_c':float_value(options.get('thermal_audit_limit_c',1.3),'Independent temperature comparison limit',.05,45.)}


def _background(capture,options,reference):
    actual = pressure._donor(capture,reference)
    method = pressure.accepted_method(options)
    model = calibration.calibrate(actual,options,method)
    working = detector.calibrate(capture,options)
    receipts = environment.at_state(capture,options)
    sensor = calibration.read_response(capture,working,options,receipts.state.key,method)
    return model,receipts,sensor


def _appearance(model,observation,local,partial_oxy):
    zero,t,d,s = model.coefficients
    jacobian = t+s*partial_oxy
    computed = np.divide(observation.values-zero-d*partial_oxy,jacobian,
                         out=np.zeros(local.shape),where=np.abs(jacobian)>1e-9)
    optical = computed+calibration.REFERENCE_TEMPERATURE_C
    cov = pressure._model_uncertainty(model,optical,partial_oxy,model.covariance)
    return optical,np.sqrt(np.maximum(cov,0)+observation.sd**2)/np.maximum(np.abs(jacobian),1e-9),jacobian


def _within_box(field,x,y,r):
    yy,xx = np.indices(field,dtype=float)
    distance = np.hypot(yy-y,xx-x)
    return distance,distance<=r


def _normal_flag(qualifies,region):
    flags = np.zeros(region.shape,dtype=np.uint16)
    mark(flags,~region,Reason.OUTSIDE_REGION)
    mark(flags,region&~qualifies,Reason.PARTNER_MISSING)
    return flags


def check_at_gauge(capture,options,reference=None):
    calibrator,physical,lens = _background(capture,options,reference)
    cfg = _parameters(options)
    thermo = physical.temperature
    gas = physical.oxygen
    region = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    taps = environment.physical_taps(capture,states=(physical.state.key,))
    if not taps:
        raise InputError('An independent temperature audit needs a separate pressure gauge recorded during the optical state.')
    order = np.full(capture.shape,np.inf)
    diagnostic = np.full(capture.shape,np.nan)
    sigma = np.full(capture.shape,np.nan)
    predicted = np.full(capture.shape,np.nan)
    corrected_p = np.full(capture.shape,np.nan)
    status = np.zeros(capture.shape,dtype=np.uint16)
    records = []
    qualified = lens.valid & thermo.valid & gas.valid & region
    for sample in taps:
        x,y = sample.pixel
        distances,inspect = _within_box(capture.shape,x,y,cfg['radius'])
        current = inspect & qualified & environment.timestamp_link(capture,sample,cfg['maximum_skew_s'])
        expected = sample.pressure_kpa*gas.values
        estimate,error,slope = _appearance(calibrator,lens,inspect,expected)
        current &= np.abs(slope)>=cfg['minimum_thermal_slope']
        n = int(current.sum())
        if n<cfg['minimum_pixels']:
            records.append(sample.public()|{'thermal_observed_pixels':n,'status':'Insufficient physical gauge overlap or thermal sensitivity'})
            continue
        delta = estimate-thermo.values
        surplus = np.hypot(error,capture.sensor['temperature_sd_c'])
        flags = np.where(np.abs(delta)<=np.maximum(cfg['permitted_temperature_error_c'],2.5*surplus),1,2)
        primary = current & (distances<order)
        order[primary] = distances[primary]
        diagnostic[primary] = delta[primary]
        predicted[primary] = estimate[primary]
        sigma[primary] = surplus[primary]
        recovered_pressure = calibrator.partial(lens.values,thermo.values)
        corrected_p[primary] = np.divide(recovered_pressure[primary],np.maximum(gas.values[primary],1e-6))-sample.pressure_kpa
        status[primary] = flags[primary]
        records.append(sample.public()|{'thermal_observed_pixels':n,'reported_independent_film_thermometer_c':float(np.median(thermo.values[current])),
                           'conditional_optical_temperature_c':float(np.median(estimate[current])),
                           'optical_temperature_residual_c':float(np.median(delta[current])),
                           'temperature_passing_gauge_pixels':int(np.count_nonzero(current&(flags==1)))})
    p = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    x,y = p
    return LocalThermalTest(thermo.values,predicted,diagnostic,corrected_p,sigma,status,_normal_flag(status>0,region),{
         'temperature_audit_uses_real_pressure_not_reestimation_from_same_optical_rate':True,
         'actual_source_temperature_is_retained_separately':True,'known_volume_gauge_rows':records,'pressure_reference_method':calibrator.method,
         'calibration_withheld_test':list(calibrator.rerun),'purely_optical_temperature_comparison_pixels':int(np.count_nonzero(status)),
         'observed_thermometer_disagreement_pixels':int(np.count_nonzero(status==2)),'physical_gauge_radius_px':cfg['radius'],
         'diagnostic_result_does_not_replace_thermometer':True,
         'native_station':{'native_thermometer':thermo.read(x,y),'conditional_temperature_c':float(predicted[y,x]) if status[y,x] else None,
                       'pressure_discrepancy_at_original_thermometer_kpa':float(corrected_p[y,x]) if status[y,x] else None}})


def thermal_derivative(capture,options,reference=None):
    result = pressure.measurement(capture,options,reference)
    model = result.model
    thermal = result.thermal_input
    partial = result.oxygen_kpa
    slope = model.slope(thermal)
    partial_derivative = -(model.coefficients[1]+model.coefficients[3]*partial)/np.maximum(slope,1e-9)
    total_derivative = np.divide(partial_derivative,result.oxygen_fraction,out=np.zeros(capture.shape),where=result.valid)
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = result.flags.copy()
    mark(flags,~area,Reason.OUTSIDE_REGION)
    cutoff = float_value(options.get('thermal_pressure_derivative_limit',.76),'Pressure sensitivity warning in kPa per degree',.01,20.)
    above = (flags==0)&(np.abs(total_derivative)>=cutoff)
    return total_derivative,partial_derivative,above,flags,{'significant_temperature_coupling_pixels':int(above.sum()),
         'thermal_pressure_derivative_limit_kpa_c':cutoff,'assumption_fixed_observed_optical_response':True,
         'absolute_pressure_differential_only_with_sensor_fraction':True,'calibration_coefficient_receipt':model.public()}
