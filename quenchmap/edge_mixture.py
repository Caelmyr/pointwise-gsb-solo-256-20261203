"""Compare optical mixing of two witnessed chamber pressures near native boundaries."""

from dataclasses import dataclass

import numpy as np

from . import calibration, decay, detector, environment, pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, key_value, points


@dataclass(frozen=True)
class BoundaryFit:
    first_share: np.ndarray
    fitted_ratio: np.ndarray
    improvement: np.ndarray
    held_residual: np.ndarray
    no_mix_held_residual: np.ndarray
    fitting_mask: np.ndarray
    compare_mask: np.ndarray
    stats: dict


def _pressure_sources(capture,state,options):
    rows = environment.physical_taps(capture,states=(state.key,), roles={'monitor'})
    if len(rows)<2:
        raise InputError('Optical boundary mixing needs independently gauged neighboring sealed cells.')
    different = {row.name:row for row in rows}
    labels = options.get('adjacent_pressure_taps',[rows[0].name,rows[1].name])
    if not isinstance(labels,list) or len(labels)!=2:
        raise InputError('Select two actual distinct pressure-tap names from the original optical state.')
    pair = tuple(key_value(one,'Original adjacent pressure tap name') for one in labels)
    if pair[0]==pair[1] or any(key not in different for key in pair):
        raise InputError('Both neighboring pressure gauge choices must be distinct and physically observed.')
    return different[pair[0]],different[pair[1]]


def _select_hold(bank,options):
    record = bank.records[-1][1].counter
    counter = int_value(options.get('withheld_transition_gate_counter',record),'Withheld true transition gate number',0,2**45)
    raw_index = [i for i,(_,gate) in enumerate(bank.records) if gate.counter==counter]
    if len(raw_index)!=1:
        raise InputError('The held boundary gate is not an original exposure for this chamber state.')
    return raw_index[0]


def _pressure_response_curves(model,settings,conditions,known_a,known_b):
    temperature = conditions.temperature.values
    molar = conditions.oxygen.values
    pressure_a = molar*known_a
    pressure_b = molar*known_b
    rate_a = model.response(temperature,pressure_a)
    rate_b = model.response(temperature,pressure_b)
    gate_wall_tolerance = float_value(settings.get('near_wall_pressure_margin_kpa',.45),'Physical boundary calibration margin',0.,3.)
    covered = (conditions.temperature.valid&conditions.oxygen.valid& (rate_a>0)&(rate_b>0)
               &model.domain(pressure_a,temperature,gate_wall_tolerance)&model.domain(pressure_b,temperature,gate_wall_tolerance))
    return np.clip(rate_a,.00001,4.),np.clip(rate_b,.00001,4.),covered


def _model_columns(one,two,starts,widths):
    a = decay.finite_kernel(one[None,...],starts,widths)
    b = decay.finite_kernel(two[None,...],starts,widths)
    return a,b


def _nonnegative_pair(first,last,weights,measured):
    g00 = np.sum(weights*first*first,axis=0)
    g01 = np.sum(weights*first*last,axis=0)
    g11 = np.sum(weights*last*last,axis=0)
    d0 = np.sum(weights*measured*first,axis=0)
    d1 = np.sum(weights*measured*last,axis=0)
    determinant = g00*g11-g01*g01
    qualified = determinant>np.maximum(g00*g11,1e-9)*1e-6
    a = np.divide(g11*d0-g01*d1,determinant,out=np.zeros(g00.shape),where=qualified)
    b = np.divide(g00*d1-g01*d0,determinant,out=np.zeros(g00.shape),where=qualified)
    only_a = np.divide(d0,g00,out=np.zeros(g00.shape),where=g00>1e-10)
    only_b = np.divide(d1,g11,out=np.zeros(g00.shape),where=g11>1e-10)
    single_loss_a = np.sum(weights*np.square(measured-first*only_a),axis=0)
    single_loss_b = np.sum(weights*np.square(measured-last*only_b),axis=0)
    one_closer = single_loss_a<=single_loss_b
    failure = (a<0)|(b<0)|~qualified
    a = np.where(failure,np.where(one_closer,only_a,0.),a)
    b = np.where(failure,np.where(one_closer,0.,only_b),b)
    return a,b,qualified,single_loss_a,single_loss_b


def measure(capture,options,other=None):
    donor = pressure._donor(capture,other)
    model = calibration.calibrate(donor,options,'lifetime')
    cam = detector.calibrate(capture,options)
    conditions = environment.at_state(capture,options)
    bank = decay.original_bank(capture,cam,conditions.state.key)
    first_tap,second_tap = _pressure_sources(capture,conditions.state,options)
    margin = float_value(options.get('maximum_gauge_sync_gap_s',.034),'Maximum calibration clock gap',1e-7,10.)
    if not all(environment.timestamp_link(capture,tap,margin) for tap in (first_tap,second_tap)):
        raise InputError('Both independent neighboring gauges must bind to the actual optical state on their clocks.')
    f0,f1,local = _pressure_response_curves(model,options,conditions,first_tap.pressure_kpa,second_tap.pressure_kpa)
    held = _select_hold(bank,options)
    retained = np.arange(len(bank.records))!=held
    if int(retained.sum())<4:
        raise InputError('Optical heterogeneity needs at least four fitted native gate codes and an independent held gate.')
    joint = bank.valid.copy()
    joint[held] = False
    measured = np.where(joint,bank.values,0.)
    weights = np.divide(1.,bank.variance,out=np.zeros_like(bank.variance),where=joint & (bank.variance>0))
    early,late = _model_columns(f0,f1,bank.opens,bank.widths)
    a,b,stable,sole_a,sole_b = _nonnegative_pair(early,late,weights,measured)
    network = early*a+late*b
    pair_cost = np.sum(weights*(measured-network)**2,axis=0)
    old_cost = np.minimum(sole_a,sole_b)
    gain = old_cost-pair_cost
    fraction = np.divide(a,a+b,out=np.zeros(capture.shape),where=(a+b)>0)
    shell = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    physical = ((joint.sum(axis=0)>=4)&stable&local&shell)
    margin = float_value(options.get('minimum_boundary_component_share',.1),'Minimum original share at pressure boundary',.005,.49)
    confirmed = physical & (fraction>=margin) & (fraction<=1-margin)
    two_fits = float_value(options.get('minimum_boundary_mix_fit_gain',7.),'Minimum real two-pressure fit gain',.1,200.)
    cut = confirmed&(gain>=two_fits)
    ordinary = decay.fit(capture,cam,options,state=conditions.state.key,allow=[bank.records[i][0] for i in np.flatnonzero(retained)])
    chosen = bank.records[held][1]
    hold_single = ordinary.amplitude*decay.finite_kernel(ordinary.inverse_us,chosen.start_us,chosen.width_us)
    residual = bank.values[held]-network[held]
    hold_single_error = bank.values[held]-hold_single
    observed_return = confirmed & bank.valid[held] & ordinary.valid
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    receipt = {'first_pressure_tap':first_tap.public(),'second_pressure_tap':second_tap.public(),
               'no_mixed_pressure_is_claimed_as_a_third_chamber':True,
               'mixed_intensity_is_conditioned_on_the_two_actual_gauge_pressures':True,
               'one_unfitted_camera_gate':chosen.public(),
               'admitted_mixture_map_pixels':int(cut.sum()),'independent_band_receipt_pixels':int(observed_return.sum()),
               'joint_fraction_and_training_residual_bound':[margin,two_fits],
               'decoded_native_station':{'pixel':[x,y], 'first_gauge_optical_share':float(fraction[y,x]) if physical[y,x] else None,
                     'supported_gate_fit_gain':float(gain[y,x]) if physical[y,x] else None,
                     'independent_mixture_residual_counts':float(residual[y,x]) if observed_return[y,x] else None,
                     'independent_single_rate_residual_counts':float(hold_single_error[y,x]) if observed_return[y,x] else None}}
    return BoundaryFit(fraction,np.stack((a,b)),gain,residual,hold_single_error,physical,observed_return,receipt)
