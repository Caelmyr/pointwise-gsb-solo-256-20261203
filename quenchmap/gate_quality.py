"""Check excitation-gate timing, saturation and independent finite-window evidence."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from . import decay, detector
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


def _subset(capture,options):
    _,state = capture.state(options.get('state'))
    gates = capture.state_gates(state.key)
    if len(gates)>72:
        raise InputError('Choose a physical state with no more than 72 original gates.')
    return gates,state


def _gate_time_union(gates,covered):
    stops = sorted({bound for _,row in gates for bound in (row.start_us,row.stop_us)})
    measure = np.zeros(covered.shape[1:])
    overlaps = np.zeros_like(measure)
    widths = np.zeros_like(measure)
    largest = np.zeros_like(measure)
    packet = []
    for a,b in pairwise(stops):
        live = [i for i,(_,gate) in enumerate(gates) if gate.start_us<=a and gate.stop_us>=b]
        local = np.sum(covered[live],axis=0) if live else np.zeros(covered.shape[1:],dtype=int)
        gap = local==0
        measure += (b-a)*~gap
        overlaps += (b-a)*(local>1)
        widths = np.where(gap,widths+(b-a),0.)
        largest = np.maximum(largest,widths)
        packet.append({'real_interval_us':[a,b],'scheduled_gate_counters':[gates[i][1].counter for i in live],
                       'independent_detector_pixels_with_one_or_more_real_gates':int(np.count_nonzero(~gap))})
    return measure,overlaps,largest,packet


@dataclass(frozen=True)
class Planes:
    count: np.ndarray
    coverage: np.ndarray
    strict_windows: np.ndarray
    missing: np.ndarray
    saturated: np.ndarray
    longest_gap: np.ndarray
    duration: np.ndarray
    overlaps: np.ndarray
    flags: np.ndarray
    receipt: dict


def timing(capture,options):
    originals,state = _subset(capture,options)
    shape = capture.shape
    bank = [capture.frame(index) for index,_ in originals]
    raw = np.stack([codes for codes,_ in bank])
    source = np.stack([supported for _,supported in bank])
    saturation = source&(raw>=capture.sensor['adc_ceiling_adu'])
    eligible = source&~saturation
    first = min(one.start_us for _,one in originals)
    last = max(one.stop_us for _,one in originals)
    duration = float(last-first)
    coverage,overlaps,longest,original_intervals = _gate_time_union(originals,eligible)
    gates = eligible.sum(axis=0)
    earned = float_value(options.get('minimum_temporal_photon_coverage',.25),'Minimum real shutter support fraction',.01,1.)
    max_gap = float_value(options.get('maximum_original_photon_gap_us',20.),'Maximum measured gap in optical gate duration',.01,50000.)
    minimum = int_value(options.get('minimum_original_gates',4),'Minimum physically retained gates',3,68)
    field = Box.parse(options.get('roi'),shape).mask(shape)
    qualifies = field&(gates>=minimum)&(coverage/duration>=earned)&(longest<=max_gap)
    flags = np.zeros(shape,dtype=np.uint16)
    mark(flags,~field,Reason.OUTSIDE_REGION)
    mark(flags,(gates==0)&field,Reason.MISSING_FRAME)
    x,y = points(options.get('point',[shape[1]//2,shape[0]//2]),shape)
    single = [{'actual_original':gate.public(),'uint16_read':int(raw[i,y,x]),'camera_observed':bool(source[i,y,x]),
               'raw_clips':bool(saturation[i,y,x])} for i,(_,gate) in enumerate(originals)]
    report = {'gate_physical_window_us':[first,last],'actual_union_interval_segments':original_intervals,
              'state_original_timing':state.public(),'observed_free_gates_requirement':minimum,
              'observed_qualification_pixels':int(np.count_nonzero(qualifies)),'measured_frame_groups':len(originals),
              'actual_binary_masks_used_before_sensor_clipping':True,'original_censored_codes':int(saturation.sum()),
              'unobserved_pixel_samples':int(np.count_nonzero(~source)),
              'native_station':{'coordinates':[x,y],'coverage':float(coverage[y,x]/duration),'max_loss_us':float(longest[y,x]),
                  'jointly_supported_gates':int(gates[y,x]),'accepted_measurement':bool(qualifies[y,x]),'pixels_by_gates':single}}
    return Planes(gates,coverage/duration,qualifies,np.count_nonzero(~source,axis=0),saturation.sum(axis=0),
                 longest,coverage,overlaps,flags,report)


@dataclass(frozen=True)
class GateHoldout:
    actual: np.ndarray
    predicted: np.ndarray
    signed_error: np.ndarray
    normalized_error: np.ndarray
    rate_changes: np.ndarray
    flags: np.ndarray
    receipt: dict


def held_gate(capture,options):
    gates,state = _subset(capture,options)
    if len(gates)<5:
        raise InputError('A finite gate prediction requires at least four other actual optical values.')
    requested = int_value(options.get('withheld_gate_counter',gates[-1][1].counter),'Actual independent gate counter',0,2**45)
    chosen = [(i,row) for i,row in gates if row.counter==requested]
    if len(chosen)!=1:
        raise InputError('The requested true held optical gate is absent in the chosen physical state.')
    original_index,original = chosen[0]
    camera = detector.calibrate(capture,options)
    fit = decay.fit(capture,camera,options,state=state.key,allow=[i for i,_ in gates if i!=original_index])
    overall = decay.fit(capture,camera,options,state=state.key)
    held = detector.observe(capture,camera,original_index)
    predicted = fit.amplitude*decay.finite_kernel(fit.inverse_us,original.start_us,original.width_us)
    difference = held.value-predicted
    covariance_scale = np.maximum(1.,fit.standardized_error)
    expected_var = held.variance+(covariance_scale*predicted*fit.rate_sd*original.start_us)**2
    standard = np.divide(difference,np.sqrt(expected_var),out=np.zeros(capture.shape),where=np.isfinite(expected_var)&(expected_var>0))
    whole = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = held.flags|fit.flags
    mark(flags,~whole,Reason.OUTSIDE_REGION)
    full = flags==0
    accepted = float_value(options.get('independent_gate_error_sigma',4.2),'Maximum physical held gate error in sigma',.5,20.)
    mismatch = full&(np.abs(standard)>accepted)
    rate = np.where(overall.valid,fit.inverse_us-overall.inverse_us,np.nan)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    report = {'test_gate_is_absent_from_pressure_optical_fit':True,'original_held_gate':original.public(),
              'independent_corrected_gate_checked_pixels':int(full.sum()),'actually_failed_original_gate_pixels':int(mismatch.sum()),
              'maximum_optical_gate_sigma_limit':accepted,'fitted_physical_gates':[row.public() for index,row in gates if index!=original_index],
              'native_station':{'coordinates':[x,y],'independent_corrected_uint16':int(held.raw[y,x]),
                         'independent_gate_input_supported':bool(held.valid[y,x]),'expected_calibrated_code':float(predicted[y,x]) if fit.valid[y,x] else None,
                         'standardized_independent_gate_error':float(standard[y,x]) if full[y,x] else None,
                         'fitting_gate_signal':fit.point(x,y)}}
    return GateHoldout(held.value,predicted,difference,standard,rate,flags,report)
