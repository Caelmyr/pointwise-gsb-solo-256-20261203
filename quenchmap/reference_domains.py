"""Review the pressure and temperature domain actually supported by gauged original states."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from . import calibration, pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Hull:
    offset: np.ndarray
    scale: np.ndarray
    nodes: np.ndarray
    equations: np.ndarray

    @classmethod
    def learned(cls,witnesses):
        data = np.array([(row.temperature,row.partial_pressure) for row in witnesses])
        if len(data)<4:
            raise InputError('A measured thermal and oxygen pressure hull needs four actual optical standards.')
        low = np.min(data,axis=0)
        high = np.max(data,axis=0)
        stretch = high-low
        if np.any(stretch<1e-8):
            raise InputError('The pressure standard training does not span both independently measured axes.')
        coordinates = (data-low)/stretch
        try:
            envelope = ConvexHull(coordinates)
        except QhullError as exc:
            raise InputError('The actual independent pressure standards do not span a noncollinear range.') from exc
        return cls(low,stretch,data[envelope.vertices],envelope.equations)

    def distance(self,temp,partial):
        tn = (np.asarray(temp)-self.offset[0])/self.scale[0]
        pn = (np.asarray(partial)-self.offset[1])/self.scale[1]
        bound = np.full(np.broadcast_shapes(tn.shape,pn.shape),-np.inf)
        for theta,oxy,offset in self.equations:
            bound = np.maximum(bound,theta*tn+oxy*pn+offset)
        return bound

    def overlap_axes(self,temp,partial,margins):
        return np.maximum.reduce([self.distance(temp+tunit*margins[0],partial+ounit*margins[1])
                                  for tunit,ounit in ((-1,-1),(-1,1),(1,-1),(1,1))])

    def public(self):
        return {'training_support_vertices_degC_kPa':self.nodes.tolist(),
                'original_thermal_and_oxygen_pressure_ranges':self.scale.tolist(),
                'units':['°C','kPa oxygen partial']}


@dataclass(frozen=True)
class DomainRead:
    estimate: object
    geometric_distance: np.ndarray
    rigorous_distance: np.ndarray
    statuses: np.ndarray
    flags: np.ndarray
    receipt: dict


def _optional_quantile(values,which,probability):
    return float(np.quantile(values[which],probability)) if which.any() else None


def review(capture,options,other=None):
    measured = pressure.measurement(capture,options,other)
    hull = Hull.learned(measured.model.training)
    local = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    common = measured.partial_valid&local
    t = measured.thermal_input
    o = measured.oxygen_kpa
    central = hull.distance(t,o)
    multiplier = float_value(options.get('domain_uncertainty_multiplier',2.),'Thermal and pressure bounds in measured standard deviations',.5,5.)
    addition = float_value(options.get('allowed_normalized_domain_gap',0.),'Tolerance beyond actual calibration domain',0.,.4)
    full = hull.overlap_axes(t,o,(capture.sensor['temperature_sd_c']*multiplier,measured.oxygen_sd*multiplier))
    stable = common&(full<=addition)
    nominal = common&(central<=addition)
    status = np.select((stable,nominal&~stable,common&~nominal),(1,2,3),default=0)
    flags = measured.partial_flags.copy()
    mark(flags,~local,Reason.OUTSIDE_REGION)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    result = hull.public()|{'measured_fit_inside_hull_pixels':int(nominal.sum()),
             'entire_uncertainty_interval_inside_hull_pixels':int(stable.sum()),
             'native_hull_boundary_or_outside_pixels':int(np.count_nonzero(common&~stable)),
             'support_only_changes_range_qualification':True,'calibration_state_count':len(measured.model.training),
             'nominal_physical_domain_margin':addition,'measured_calibration_margin_p10':_optional_quantile(central,common,.10),
             'native_station':measured.at(x,y)|{'convex_domain_status':int(status[y,x]),
                            'link_to_actual_thermal_partial_hull':float(central[y,x]) if common[y,x] else None,
                            'worst_joint_uncertainty_corner':float(full[y,x]) if common[y,x] and np.isfinite(full[y,x]) else None},
             'pressure_requirements':measured.model.public(),'evidence_classes':{
                 '0':'No supported oxygen partial reading','1':'Full measured interval supported',
                 '2':'Central reading only','3':'Response is outside independently sampled domain'},
    }
    return DomainRead(measured,central,full,status,flags,result)


def reference_density(capture,options,other=None):
    reading = pressure.measurement(capture,options,other)
    hull = Hull.learned(reading.model.training)
    t = reading.thermal_input
    o = reading.oxygen_kpa
    scale_t = float_value(options.get('reference_temperature_station_scale_c',3.),'Actual reference temperature distance scale',.05,40.)
    scale_p = float_value(options.get('reference_partial_station_scale_kpa',3.),'Actual oxygen pressure station distance scale',.02,30.)
    similar_limit = float_value(options.get('reference_neighbourhood_radius',1.2),'Reference neighborhood distance',.03,8.)
    nearest = np.full(capture.shape,np.inf)
    number = np.zeros(capture.shape,dtype=np.uint16)
    for row in reading.model.training:
        distance = np.hypot((t-row.temperature)/scale_t,(o-row.partial_pressure)/scale_p)
        nearest = np.minimum(nearest,distance)
        number += distance<=similar_limit
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = reading.partial_flags.copy()
    mark(flags,~area,Reason.OUTSIDE_REGION)
    minimum = int_value(options.get('minimum_local_reference_neighbors',2),'Minimum actually observed nearby gauge standards',1,60)
    good = (flags==0)&(number>=minimum)&(hull.distance(t,o)<=0)
    station = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    x,y = station
    return nearest,number,good,flags,{'physical_reference_temperature_scale_c':scale_t,'reference_oxygen_scale_kpa':scale_p,
          'actual_review_calibration_rows':[obs.public() for obs in reading.model.training],
          'locally_supported_pressure_pixels':int(good.sum()),'minimum_real_neighbor_count':minimum,
          'local_native_station':reading.at(x,y)|{'overlapping_pressure_standards':int(number[y,x]),'supported_locally':bool(good[y,x])}}


def _observation_rows(source,options,method):
    raw,unavailable = calibration.observations(source,options,method)
    train = tuple(item for item in raw if item.tap.role=='training')
    other = tuple(item for item in raw if item.tap.role=='witness')
    return train,other,unavailable


def leave_one_standard(source, options):
    method = pressure.accepted_method(options)
    train,independent,absent = _observation_rows(source,options,method)
    if not 6<=len(train)<=65:
        raise InputError('Independent per-gauge influence requires 6–65 actually observed training standards.')
    approved = float_value(options.get('calibration_influence_limit_kpa',2.),'Independent absolute-pressure limit',.05,55.)
    all_checks = []
    accepted = 0
    never_reuse = []
    for row in train:
        others = tuple(item for item in train if item is not row)
        coefficient,covariance,rms,cond = calibration._bounded_fit(others,method)
        bounds = calibration._physical_domain(others)
        result = calibration._validation_passes((row,),coefficient,bounds)[0]
        extra = calibration._validation_passes(independent,coefficient,bounds)
        tolerable = result['absolute_independent_pressure_error_kpa'] is not None and result['absolute_independent_pressure_error_kpa']<=approved
        accepted += tolerable
        item = {'held_training_reference':result,'pressure_tap_identity':row.tap.name,'real_original_state_id':row.tap.state,
                'remaining_reference_rank_condition':cond,'remaining_maximum_optical_residual':rms,
                'independent_taps_unseen_in_any_training_fit':list(extra),'replace_safe_at_held_original':bool(tolerable)}
        all_checks.append(item)
        if not tolerable:
            never_reuse.append(row.tap.state)
    return {'normal_pressure_model_method':method,'independent_train_tap_count':len(train),
            'withholding_retains_precision_for_taps':accepted,'pressure_reference_residual_limit_kpa':approved,
            'missing_original_taps':list(absent),'individual_original_holdout_fits':all_checks,
            'reference_states_where_one_omission_can_change_the_decision':never_reuse}
