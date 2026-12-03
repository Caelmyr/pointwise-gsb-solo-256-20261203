"""Invert original optical quenching into independently supported gas pressure fields."""

from dataclasses import dataclass

import numpy as np

from . import calibration, detector, environment
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, points


@dataclass(frozen=True)
class ImagePressure:
    absolute_kpa: np.ndarray
    oxygen_kpa: np.ndarray
    total_sd: np.ndarray
    oxygen_sd: np.ndarray
    thermal_input: np.ndarray
    oxygen_fraction: np.ndarray
    partial_flags: np.ndarray
    flags: np.ndarray
    environment: object
    response: object
    model: object
    source_datum: str

    @property
    def valid(self):
        return self.flags==0

    @property
    def partial_valid(self):
        return self.partial_flags==0

    def at(self,x,y):
        return {'native_column_row':[x,y],'reported_absolute_kpa':float(self.absolute_kpa[y,x]) if self.valid[y,x] else None,
                'reported_oxygen_kpa':float(self.oxygen_kpa[y,x]) if self.partial_valid[y,x] else None,
                'conditional_pressure_sd_kpa':float(self.total_sd[y,x]) if self.valid[y,x] else None,
                'conditional_oxygen_sd_kpa':float(self.oxygen_sd[y,x]) if self.partial_valid[y,x] else None,
                'independent_temperature':self.environment.temperature.read(x,y),'independent_gas_fraction':self.environment.oxygen.read(x,y),
                'raw_response':float(self.response.values[y,x]) if self.response.valid[y,x] else None,
                'physical_total_pressure_flags':int(self.flags[y,x]),'oxygen_pressure_flags':int(self.partial_flags[y,x])}

    def public(self,mask=None):
        in_region = np.ones(self.flags.shape,dtype=bool) if mask is None else mask
        total = self.valid&in_region
        partial = self.partial_valid&in_region
        concord = {'qualified_absolute_pixels':int(total.sum()),'qualified_oxygen_partial_pixels':int(partial.sum()),
                   'only_oxygen_partial_pixels':int(np.count_nonzero(partial&~total)),
                   'absolute_pressure_median_kpa':float(np.median(self.absolute_kpa[total])) if total.any() else None,
                   'oxygen_pressure_median_kpa':float(np.median(self.oxygen_kpa[partial])) if partial.any() else None,
                   'film_state_and_sensor_clocks':self.environment.public(),
                   'separate_gas_fraction_is_required_for_total_pressure':True,'linked_pressure_calibration_source':self.source_datum,
                   'pressure_calibration_receipt':self.model.public()}
        return concord


def _donor(capture,other):
    reference = other or capture
    if reference.info['film_id']!=capture.info['film_id']:
        raise InputError('Match the actual pressure-sensitive film batch before transferring its pressure coefficients.')
    return reference


def accepted_method(options,default='lifetime'):
    method = options.get('optical_method',default)
    if method not in ('lifetime','colour'):
        raise InputError('Choose a measured lifetime or two-colour pressure response.')
    return method


def _model_uncertainty(model,temperature,oxygen_p,baseline_covariance):
    base = calibration.basis(temperature,oxygen_p)
    passed = np.einsum('...i,ij,...j->...',base,baseline_covariance,base,optimize=True)
    return np.maximum(passed,0)


def _calculate(response,env,model,sensor,options,source_datum):
    thermal = env.temperature.values
    gas = env.oxygen.values
    partial = model.partial(response.values,thermal)
    slope = model.slope(thermal)
    derivative_t = (model.coefficients[1]+model.coefficients[3]*partial)/np.maximum(slope,1e-12)
    calibration_variance = _model_uncertainty(model,thermal,partial,model.covariance)
    response_sd = np.sqrt(response.sd**2+calibration_variance)/np.maximum(slope,1e-12)
    oxygen_error = np.hypot(response_sd,np.abs(derivative_t)*sensor['temperature_sd_c'])
    partial_flags = response.derived.flags.copy() | env.temperature.flags
    margin = float_value(options.get('reference_oxygen_margin_kpa',.18),'Explicit guard on original gauge partial-pressure range',0.,4.)
    mark(partial_flags,(partial_flags==0)&((slope<=1e-8)|(partial<0)),Reason.PHYSICAL_RANGE)
    mark(partial_flags,(partial_flags==0)&(~model.domain(partial,thermal,margin)),Reason.CALIBRATION_LIMIT)
    flags = partial_flags | env.oxygen.flags
    fraction_floor = float_value(options.get('minimum_supported_oxygen_fraction',.014),'Minimum separately known oxygen mole fraction',.0002,1.)
    mark(flags,(flags==0)&(gas<fraction_floor),Reason.PHYSICAL_RANGE)
    absolute = np.divide(partial,gas,out=np.zeros(thermal.shape),where=gas>=fraction_floor)
    absolute_error = np.divide(np.hypot(oxygen_error,np.abs(absolute)*sensor['oxygen_sd']),gas,
                               out=np.zeros(thermal.shape),where=gas>=fraction_floor)
    maximum = float_value(options.get('maximum_reportable_pressure_kpa',165.),'Maximum fitted absolute pressure in kPa',1.,250.)
    mark(flags,(flags==0)&((absolute<0)|(absolute>maximum)),Reason.PHYSICAL_RANGE)
    return ImagePressure(absolute,partial,absolute_error,oxygen_error,thermal,gas,partial_flags,flags,env,response,model,source_datum)


def derive(capture,camera,reference,model,options,state=None):
    conditions = environment.at_state(capture,options,state)
    if not model.witnessed(float_value(options.get('maximum_held_gauge_error_kpa',2.5),'Maximum independent absolute gauge mismatch',.04,25.)):
        raise InputError('The separately withheld pressure gauges do not support this calibration.')
    response = calibration.read_response(capture,camera,options,conditions.state.key,model.method)
    return _calculate(response,conditions,model,capture.sensor,options,reference.input_hash)


def measurement(capture,options,other=None,method=None):
    model_method = method or accepted_method(options)
    reference = _donor(capture,other)
    estimate = calibration.calibrate(reference,options,model_method)
    camera = detector.calibrate(capture,options)
    return derive(capture,camera,reference,estimate,options)


def compare_colour(capture,options,other=None):
    reference = _donor(capture,other)
    camera = detector.calibrate(capture,options)
    lifetime = derive(capture,camera,reference,calibration.calibrate(reference,options,'lifetime'),options)
    colour = derive(capture,camera,reference,calibration.calibrate(reference,options,'colour'),options)
    limit = float_value(options.get('maximum_channel_difference_kpa',3.),'Allowed independent pressure channel difference',.05,25.)
    box = Box.parse(options.get('roi'),capture.shape)
    region = box.mask(capture.shape)
    both = lifetime.valid&colour.valid&region
    spread = np.hypot(lifetime.total_sd,colour.total_sd)
    delta = colour.absolute_kpa-lifetime.absolute_kpa
    novel = both&(np.abs(delta)>np.maximum(limit,2.5*spread))
    state = np.select((both&~novel,both&novel,lifetime.valid&~colour.valid&region,~lifetime.valid&colour.valid&region),
                      (1,2,3,4),default=0)
    x,y = points(options.get('point',[(box.left+box.right)//2,(box.top+box.bottom)//2]),capture.shape)
    return lifetime,colour,delta,state,both,{'same_datum':capture.info['field_id'],'true_common_pressure_pixels':int(both.sum()),
                'channel_disagreement_pixels':int(novel.sum()),'lifetime_only_pixels':int(np.count_nonzero(state==3)),
                'colour_only_pixels':int(np.count_nonzero(state==4)),'maximum_nominal_colour_difference_kpa':limit,
                'comparison_classes':{'0':'Missing both','1':'Agrees under independent support','2':'Disagrees',
                                      '3':'Lifetime only','4':'Colour only'},
                'actual_originals':{'lifetime':lifetime.public(region),'independent_colour':colour.public(region)},
                'actual_optical_channels':colour.response.derived.public(),
                'native_station':{'lifetime':lifetime.at(x,y),'colour':colour.at(x,y),'qualification':int(state[y,x])}}


def thermal_sensitivity(capture,options,reference=None):
    baseline = measurement(capture,options,reference,accepted_method(options))
    benchmark = float_value(options.get('fixed_temperature_c',24.),'Independent benchmark-only film temperature',-60.,110.)
    env = baseline.environment
    reference_values = np.full(capture.shape,benchmark)
    fictitious = environment.ObservedField(reference_values,env.temperature.valid,env.temperature.flags,
                                           env.temperature.time_s,'Diagnostic fixed temperature','°C')
    counterfactual_env = environment.LocalEnvironment(fictitious,env.oxygen,env.state,env.scoped_clock_s)
    trial = _calculate(baseline.response,counterfactual_env,baseline.model,capture.sensor,options,baseline.source_datum)
    delta = baseline.absolute_kpa-trial.absolute_kpa
    valid = baseline.valid&trial.valid
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    limit = float_value(options.get('thermal_countercheck_limit_kpa',1.8),'Pressure error from fixed film temperature',.05,25.)
    differs = valid&(np.abs(delta)>limit)
    return baseline,trial,delta,valid,{'declared_benchmark_temperature_c':benchmark,
        'fixed_temperature_is_diagnostic_only':True,'independent_thermometer_correction_required_pixels':int(differs.sum()),
        'thermal_pressure_change_rms_kpa':float(np.sqrt(np.mean(delta[valid]**2))) if valid.any() else None,
        'original_actual_and_benchmark_at_station':[baseline.at(x,y),trial.at(x,y)],
        'normalized_pressure_model':baseline.model.public(),'pressure_change_threshold_kpa':limit}
