"""Evaluate the optical counts predicted by independently known chamber thermodynamics."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from . import calibration, decay, detector, environment, pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, key_value, points


@dataclass(frozen=True)
class Forward:
    counts: np.ndarray
    proposal: np.ndarray
    change: np.ndarray
    sigma: np.ndarray
    support: np.ndarray
    rate: np.ndarray
    flags: np.ndarray
    across_region: np.ndarray
    receipt: dict


def _clocked_tap(capture,options,state):
    candidates = environment.physical_taps(capture,states=(state.key,))
    if not candidates:
        raise InputError('Select an acquisition that actually recorded an independent pressure tap for this state.')
    identity = key_value(options.get('verify_tap',candidates[0].name),'Physical original pressure tap')
    actual = next((prior for prior in candidates if prior.name==identity),None)
    if actual is None:
        raise InputError('The configured original pressure tap was not observed at the optical state.')
    limit = float_value(options.get('maximum_gauge_sync_gap_s',.034),'Allowed time separation from original gauge',1e-7,10.)
    if not environment.timestamp_link(capture,actual,limit):
        raise InputError('The independent pressure tap lies outside the allowable optical acquisition time window.')
    return actual


def _supported_area(capture,options,location):
    x,y = location
    radius = int_value(options.get('forward_tap_read_radius_px',8),'Physically supported neighborhood of actual gauge in pixels',1,35)
    v,u = np.indices(capture.shape)
    active = (u-x)**2+(v-y)**2<=radius**2
    entered = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    return active & entered,radius


def _witness_gate(bank,options):
    held = int_value(options.get('forward_held_counter',bank.records[-1][1].counter),'Original held optical shutter',0,2**45)
    matches = tuple(i for i,(_,one) in enumerate(bank.records) if one.counter==held)
    if len(matches)!=1:
        raise InputError('The actual held optical gate is not part of the selected original chamber state.')
    return matches[0]


def _sample_pressure(data,conditions,reference,options):
    actual = data.pressure_kpa
    fraction = conditions.oxygen.values
    t = conditions.temperature.values
    partial = actual*fraction
    rates = reference.response(t,partial)
    tolerance = float_value(options.get('reference_oxygen_margin_kpa',.18),'Explicit optical calibration range guard',0.,4.)
    in_domain = ((rates>0)&conditions.oxygen.valid&conditions.temperature.valid&reference.domain(partial,t,tolerance))
    derivative = reference.slope(t)
    beta = reference.coefficients
    coeff_cov = calibration.basis(t,partial)
    sys = np.maximum(np.einsum('...i,ij,...j->...',coeff_cov,reference.covariance,coeff_cov,optimize=True),0.)
    return rates,partial,in_domain,sys,derivative,beta


def _independent_variance(capture,tap,conditions,knows):
    rates,part,domain,model_error,uncertainty,beta = knows
    thermometer_error = np.square((beta[1]+beta[3]*part)*capture.sensor['temperature_sd_c'])
    gas_error = np.square(uncertainty*tap.pressure_kpa*capture.sensor['oxygen_sd'])
    gauge_error = np.square(uncertainty*conditions.oxygen.values*tap.sd_kpa)
    return rates,domain,np.sqrt(thermometer_error+gas_error+gauge_error+model_error)


def _independent_amplitude(bank,rate,held):
    fixed = np.clip(rate,.00001,4.)
    design = decay.finite_kernel(fixed[None,...],bank.opens,bank.widths)
    valid = bank.valid.copy()
    valid[held] = False
    weights = np.divide(1.,np.maximum(bank.variance,1.),out=np.zeros_like(bank.variance),where=valid)
    measured = np.where(valid,bank.values,0.)
    aim,inverse_amp = decay._amplitude(design,measured,weights)
    amplitude_uncertainty = np.sqrt(np.divide(1.,inverse_amp,out=np.zeros(aim.shape),where=inverse_amp>1e-12))
    design_held = design[held]
    return aim,amplitude_uncertainty,design_held,valid


def verify(capture,options,other=None):
    reference = pressure._donor(capture,other)
    fitted = calibration.calibrate(reference,options,'lifetime')
    threshold = float_value(options.get('maximum_held_gauge_error_kpa',2.5),'Maximum pressure calibration held error',.04,25.)
    if not fitted.witnessed(threshold):
        raise InputError('Respond only from a pressure-sensitive calibration supported by its physically separate pressure witness.')
    conditions = environment.at_state(capture,options)
    tap = _clocked_tap(capture,options,conditions.state)
    in_gauge,radius = _supported_area(capture,options,tap.pixel)
    camera = detector.calibrate(capture,options)
    bank = decay.original_bank(capture,camera,conditions.state.key)
    held = _witness_gate(bank,options)
    known = _sample_pressure(tap,conditions,fitted,options)
    rate,allowed,sd = _independent_variance(capture,tap,conditions,known)
    amplitude,amp_noise,transfer,keep = _independent_amplitude(bank,rate,held)
    frame = bank.records[held][1]
    observed = bank.values[held]
    predicted = transfer*amplitude
    _,derivative = decay.kernel_with_derivative(np.clip(rate,.00001,4.),frame.start_us,frame.width_us)
    propagated = np.hypot(amp_noise*transfer,np.abs(amplitude*derivative)*sd)
    sigma = np.sqrt(bank.variance[held]+propagated**2)
    difference = observed-predicted
    fixed_roi = in_gauge&allowed
    count = keep.sum(axis=0)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~in_gauge,Reason.OUTSIDE_REGION)
    mark(flags,in_gauge&~allowed,Reason.CALIBRATION_LIMIT)
    mark(flags,in_gauge&(count<3),Reason.PARTNER_MISSING)
    mark(flags,in_gauge&~bank.valid[held],Reason.MISSING_FRAME)
    mark(flags,in_gauge&(amplitude<=0),Reason.LOW_OPEN_SIGNAL)
    keep = flags==0
    outlier = float_value(options.get('pressure_forward_sigma_limit',3.6),'Actual pressure-model held gate limit in optical sigma',.5,20.)
    okay = keep&(np.abs(difference)<=outlier*sigma)
    classification = np.select((okay,keep&~okay,fixed_roi&~keep),(1,2,3),default=0)
    x,y = points(options.get('point',list(tap.pixel)),capture.shape)
    receipt = {'selected_measured_pressure_tap':tap.public(),'actual_withheld_optical_gate':frame.public(),
               'no_pressure_fitting_from_test_camera_gate':True,'gain_only_fitted_from_separate_originals':True,
               'recorded_gauge_spatial_scope_px':radius,'admitted_original_optical_comparison_pixels':int(keep.sum()),
               'optical_pressure_prediction_agrees_in_held_gate_pixels':int(okay.sum()),
               'held_gate_status_codes':{'0':'Outside gauge optical region','1':'Agrees','2':'Measured discrepancy','3':'Missing independent optical gate'},
               'native_station':{'coordinates':[x,y],'observed_gate_adu':float(observed[y,x]) if keep[y,x] else None,
                     'expected_quenched_counts_adu':float(predicted[y,x]) if keep[y,x] else None,
                     'conditional_quench_rate_from_gauge':float(rate[y,x]) if allowed[y,x] else None,'pressure_original_support':bool(keep[y,x])}}
    return Forward(observed,predicted,difference,sigma,count,rate,flags,classification,receipt)


def compatibility_by_quench(capture,options,other=None):
    output = verify(capture,options,other)
    _,state = capture.state(options.get('state'))
    measured = pressure.measurement(capture,options,other)
    valid = (output.flags==0)&measured.valid
    declared = output.receipt['selected_measured_pressure_tap']['absolute_kpa']
    spatial_error = measured.absolute_kpa-declared
    read = np.divide(output.change,output.sigma,out=np.zeros(capture.shape),where=valid&(output.sigma>0))
    p_error = np.divide(spatial_error,measured.total_sd,out=np.zeros(capture.shape),where=valid&(measured.total_sd>0))
    mismatch = np.hypot(read,p_error)
    score = float(chi2.ppf(.995,2))**.5
    joint = valid&(mismatch<score)
    flags = output.flags | measured.flags
    return spatial_error,read,mismatch,flags,output.receipt|{'current_original_state':state.public(),
        'physically_conditioned_joint_pressure_and_gate_checks':int(joint.sum()),
        'maximum_suggested_joint_conditional_discrepancy':score,
        'calibration_concurrence_is_conditional_not_fully_independent_statistics':True}
