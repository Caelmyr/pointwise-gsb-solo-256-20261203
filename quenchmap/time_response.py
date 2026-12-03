"""Compare optical coating lag with the independent physical pressure-tap clock."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import minimize_scalar

from . import calibration, detector, environment, pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, key_value, points


def _assigned_taps(capture,options):
    valid,unlinked = environment.filter_taps(capture,options,{'monitor'})
    station = key_value(options.get('tap',valid[0].name),'Repeated physical pressure tap')
    selected = tuple(row for row in valid if row.name==station)
    if len(selected)<5 or len({one.pixel for one in selected})!=1:
        raise InputError('The optical pressure transient needs five or more synchronized observations of one fixed physical tap.')
    ordered = tuple(sorted(selected,key=lambda item:item.time_s))
    if any(a.time_s>=b.time_s for a,b in pairwise(ordered)):
        raise InputError('Actual same-tap times must strictly increase in the chamber log.')
    return ordered,unlinked


def _plateau_trace(records,margin):
    snapshots = sorted(records,key=lambda one:one.time_s)
    p0 = snapshots[0].pressure_kpa
    locations = [i for i,item in enumerate(snapshots[1:],1) if abs(item.pressure_kpa-p0)>margin]
    if not locations:
        raise InputError('No independently observed pressure step can be distinguished from the tap uncertainty.')
    index = locations[0]
    post = np.array([row.pressure_kpa for row in snapshots[index:]])
    p1 = float(np.median(post))
    if max(abs(post-p1))>margin:
        raise InputError('For a one-step film response, the independently measured after-step pressure must be a plateau.')
    return p0,p1,snapshots[index-1].time_s,snapshots[index].time_s


def _roster(capture, options, other, sources):
    reference = pressure._donor(capture,other)
    optical_mode = pressure.accepted_method(options)
    model = calibration.calibrate(reference,options,optical_mode)
    camera = detector.calibrate(capture,options)
    output = []
    for tap in sources:
        estimates = pressure.derive(capture,camera,reference,model,options,state=tap.state)
        output.append(estimates)
    return tuple(output),reference


def _prediction(tau,start,p0,p1,times):
    age = np.maximum(times-start,0.)
    return p1+(p0-p1)*np.exp(-age/tau)


def _window_fit(samples, uncertainties, valid, starts, durations, p0, p1, source_clock):
    shape = valid.shape[1:]
    best = np.full(shape,np.inf)
    picked = np.full(shape,np.nan)
    when = np.full(shape,np.nan)
    count = valid.sum(axis=0)
    weights = np.where(valid,1/np.maximum(uncertainties,.1)**2,0.)
    for start in starts:
        for duration in durations:
            projected = _prediction(duration,start,p0,p1,source_clock)
            delta = samples-projected[:,None,None]
            cost = np.sum(weights*delta**2,axis=0)
            take = (cost<best)&(count>=4)
            best = np.where(take,cost,best)
            picked = np.where(take,duration,picked)
            when = np.where(take,start,when)
    return picked,when,np.sqrt(best/np.maximum(count-2,1)),count


def _station(samples,sds,valid,clock,p0,p1,stops,bounds):
    keep = valid & np.isfinite(samples) & np.isfinite(sds)
    if keep.sum()<4:
        return None
    original = samples[keep]
    sigma = np.maximum(sds[keep],.1)
    time = clock[keep]
    candidates = []
    for start in stops:
        def cost(parameter):
            predicted = _prediction(parameter,start,p0,p1,time)
            return float(np.sum(((predicted-original)/sigma)**2))
        fit = minimize_scalar(cost,bounds=bounds,method='bounded')
        candidates.append((float(fit.fun),float(fit.x),float(start)))
    score,lag,epoch = min(candidates)
    losses = [item for item in candidates if item[0]<=score+3.84]
    return {'weighted_film_residual':score,'fitted_lag_s':lag,'compatible_delay_range_s':[min(x[1] for x in losses),max(x[1] for x in losses)],
            'one_optical_step_time_s':epoch,'compatible_step_time_bounds_s':[min(x[2] for x in losses),max(x[2] for x in losses)],
            'observed_fitted_times_s':time.tolist(),'observed_fitted_pressure_kpa':original.tolist(),
            'predicted_observations_kpa':_prediction(lag,epoch,p0,p1,time).tolist(),
            'true_tap_plateau_change_kpa':p1-p0,'pressure_lag_is_not_gas_response':True}


@dataclass(frozen=True)
class PressureChronology:
    lag_s: np.ndarray
    edge_s: np.ndarray
    residual: np.ndarray
    sample_count: np.ndarray
    maximum_disequilibrium: np.ndarray
    flags: np.ndarray
    summary: dict


def measure(capture,options,reference=None):
    taps,unlinked = _assigned_taps(capture,options)
    minimum = float_value(options.get('minimum_tap_pressure_step_kpa',2.),'Minimum true gauge pressure step',.1,100.)
    low,high,before,after = _plateau_trace(taps,minimum)
    source,calibration_source = _roster(capture,options,reference,taps)
    settings_lo = float_value(options.get('minimum_lag_s',.025),'Lower optical lag search bound',.00001,30.)
    settings_hi = float_value(options.get('maximum_lag_s',1.3),'Upper optical lag search bound',settings_lo+.000001,100.)
    time_range = np.linspace(before,after,7)
    duration = np.geomspace(settings_lo,settings_hi,
                     int_value(options.get('lag_trials',45),'Lag profile trials',12,100))
    pressure_values = np.stack([row.absolute_kpa for row in source])
    pressure_valid = np.stack([row.valid for row in source])
    uncertainties = np.stack([row.total_sd for row in source])
    optical_clock = np.array([row.environment.state.time_s for row in source])
    area = Box.parse(options.get('roi'),capture.shape)
    region = area.mask(capture.shape)
    if area.pixel_count>14_000:
        raise InputError('Choose a small native ROI for an optical lag search.')
    local = area.slices()
    time_ok = pressure_valid[:,local[0],local[1]]
    values = pressure_values[:,local[0],local[1]]
    sigma = uncertainties[:,local[0],local[1]]
    estimated,epoch,error,n = _window_fit(values,sigma,time_ok,time_range,duration,low,high,optical_clock)
    lag = np.full(capture.shape,np.nan)
    change = np.full(capture.shape,np.nan)
    residual = np.full(capture.shape,np.nan)
    whole_count = np.zeros(capture.shape)
    lag[local],change[local],residual[local],whole_count[local] = estimated,epoch,error,n
    actual_p = np.array([one.pressure_kpa for one in taps])
    raw = np.abs(pressure_values-actual_p[:,None,None])
    delay = np.max(np.where(pressure_valid,raw,-np.inf),axis=0)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~region,Reason.OUTSIDE_REGION)
    mark(flags,whole_count<4,Reason.PARTNER_MISSING)
    max_error = float_value(options.get('maximum_film_lag_model_error',4.5),'Maximum measured lag-fit error',.3,28.)
    mark(flags,(flags==0)&(residual>max_error),Reason.INCONSISTENT_CONTACT)
    x,y = points(options.get('point',list(taps[0].pixel)),capture.shape)
    point_lag = _station(pressure_values[:,y,x],uncertainties[:,y,x],pressure_valid[:,y,x],optical_clock,low,high,time_range,
                         (settings_lo,settings_hi))
    timed = [{'observed_camera_clock_s':float(time_s),'raw_pressure_tap':tap.public(),'qualified_film_pixel':bool(valid[y,x]),
             'apparent_coating_total_kpa':float(value[y,x]) if valid[y,x] else None}
             for time_s,tap,valid,value in zip(optical_clock,taps,pressure_valid,pressure_values)]
    return PressureChronology(lag,change,residual,whole_count,delay,flags,{
                'native_station_column_row':[x,y],'actual_tap_name':taps[0].name,'raw_true_pressure_plateaus_kpa':[low,high],
                'actual_pressure_step_bracket_s':[before,after],'lag_is_a_conditional_model':True,
                'true_tap_time_policy':'Gauge measured on its independently retained clock; exposure windows are separate.',
                'optical_model_eligible_pixels':int(np.count_nonzero(flags==0)),
                'temporal_native_station':point_lag,'per_state_raw_gauge_and_optical_data':timed,
                'clock_or_support_unlinked_gauges':list(unlinked),'separate_calibration_original_sha256':calibration_source.input_hash})
