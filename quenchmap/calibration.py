"""Learn a physically invertible pressure response from synchronized gauge observations."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from . import colour, decay, detector, environment
from .geometry import Box
from .native import InputError, float_value, int_value, points


REFERENCE_TEMPERATURE_C = 24.


@dataclass(frozen=True)
class GaugeObservation:
    tap: object
    data_kind: str
    optical: float
    optical_sd: float
    temperature: float
    oxygen_fraction: float
    partial_pressure: float
    cells: int
    median_input_residual: float

    def public(self):
        return self.tap.public()|{'witnessed_optical_response':self.optical,'raw_read_type':self.data_kind,
            'response_noise_sd':self.optical_sd,'independent_temperature_c':self.temperature,
            'independent_oxygen_fraction':self.oxygen_fraction,'derived_reference_oxygen_kpa':self.partial_pressure,
            'jointly_observed_detector_cells':self.cells,'native_local_report_residual':self.median_input_residual}


@dataclass(frozen=True)
class Response:
    values: np.ndarray
    sd: np.ndarray
    valid: np.ndarray
    quality: np.ndarray
    derived: object


def read_response(capture,camera,settings,state,which):
    if which=='lifetime':
        result = decay.fit(capture,camera,settings,state=state)
        return Response(result.inverse_us,result.rate_sd,result.valid,result.standardized_error,result)
    if which=='colour':
        result = colour.read(capture,camera,settings,state=state)
        return Response(result.value,result.sd,result.valid,result.sd,result)
    raise InputError('Choose the fitted optical lifetime or the independently observed two-colour response.')


def _patch(capture, tap, settings):
    x,y = tap.pixel
    height,width = capture.shape
    radius = int_value(settings.get('gauge_radius_px',4),'Pressure-gauge native neighborhood radius',1,13)
    box = Box(max(0,x-radius),max(0,y-radius),min(width,x+radius+1),min(height,y+radius+1))
    yy,xx = np.indices(capture.shape)
    return box.mask(capture.shape)&((xx-x)**2+(yy-y)**2<=radius*radius)


def _from_tap(capture,tap,response,conditions,settings,method):
    required = int_value(settings.get('minimum_gauge_pixels',12),'Minimum overlapping optical, thermal and oxygen gauge pixels',3,500)
    science = conditions.temperature.valid&conditions.oxygen.valid&response.valid
    keep = _patch(capture,tap,settings)&science
    n = int(keep.sum())
    if n<required:
        return None
    values = response.values[keep]
    returned = float(np.median(values))
    temperature = float(np.median(conditions.temperature.values[keep]))
    oxygen = float(np.median(conditions.oxygen.values[keep]))
    sd = float(np.sqrt(np.median(response.sd[keep]**2)/(n*.6) + (1.48*np.median(np.abs(values-returned))/np.sqrt(n*.6))**2))
    return GaugeObservation(tap,method,returned,max(sd,1e-8),temperature,oxygen,tap.pressure_kpa*oxygen,n,
                            float(np.median(response.quality[keep])))


def observations(capture,options,method):
    camera = detector.calibrate(capture,options)
    taps,disallowed = environment.filter_taps(capture,options,{'training','witness'})
    by_state = {}
    successes = []
    unavailable = list(disallowed)
    for tap in taps:
        if tap.state not in by_state:
            by_state[tap.state] = (read_response(capture,camera,options,tap.state,method),
                                    environment.at_state(capture,options,tap.state))
        values,environmental = by_state[tap.state]
        item = _from_tap(capture,tap,values,environmental,options,method)
        if item is None:
            unavailable.append(tap.public()|{'reason':'Not enough jointly observed detector, thermometer and oxygen pixels around this real gauge.'})
        else:
            successes.append(item)
    return tuple(successes),tuple(unavailable)


def basis(temperature,partial_pressure):
    above = np.asarray(temperature)-REFERENCE_TEMPERATURE_C
    pressure,above = np.broadcast_arrays(partial_pressure,above)
    return np.stack((np.ones(pressure.shape),above,pressure,above*pressure),axis=-1)


@dataclass(frozen=True)
class ReferenceModel:
    method: str
    coefficients: np.ndarray
    covariance: np.ndarray
    physical_bounds: tuple
    max_residual: float
    condition: float
    training: tuple
    held: tuple
    excluded: tuple
    rerun: tuple

    def response(self,temperature,partial_pressure):
        matrix = basis(temperature,partial_pressure)
        return matrix @ self.coefficients

    def slope(self, temperature):
        return self.coefficients[2]+self.coefficients[3]*(temperature-REFERENCE_TEMPERATURE_C)

    def intercept(self,temperature):
        return self.coefficients[0]+self.coefficients[1]*(temperature-REFERENCE_TEMPERATURE_C)

    def partial(self, observed, temperature):
        return (observed-self.intercept(temperature))/self.slope(temperature)

    def domain(self, partial, temperature, margin_kpa):
        lower_t,upper_t,lower_o2,upper_o2 = self.physical_bounds
        return ((temperature>=lower_t)&(temperature<=upper_t)&(partial>=lower_o2-margin_kpa)&(partial<=upper_o2+margin_kpa))

    def witnessed(self, uncertainty):
        return bool(self.rerun) and all(item['absolute_independent_pressure_error_kpa'] is not None
                                       and item['absolute_independent_pressure_error_kpa']<=uncertainty for item in self.rerun)

    def public(self):
        return {'original_response_model':self.method,'base_temperature_c':REFERENCE_TEMPERATURE_C,
                'pressure_taps_use_oxygen_partial_pressure':True,
                'coefficient_names':['baseline','temperature_shift','oxygen_pressure_slope','temperature_pressure_interaction'],
                'response_coefficients':self.coefficients.tolist(),'coefficient_covariance':self.covariance.tolist(),
                'physical_original_domain':{'temperature_c_bounds':list(self.physical_bounds[:2]),
                                            'oxygen_partial_kpa_bounds':list(self.physical_bounds[2:])},
                'original_training_rows':[item.public() for item in self.training],
                'original_held_rows':list(self.rerun),'unqualified_original_references':list(self.excluded),
                'physical_reference_rank':4,'weighted_matrix_condition':self.condition,'maximum_training_optical_residual':self.max_residual}


def _physical_domain(training):
    t = [one.temperature for one in training]
    pressure = [one.partial_pressure for one in training]
    return min(t),max(t),min(pressure),max(pressure)


def _bounded_fit(rows, kind):
    if len(rows)<5:
        raise InputError('Calibration needs at least five supported independent pressure-tap observations spanning temperature and pressure.')
    temperatures = np.array([row.temperature for row in rows])
    pressures = np.array([row.partial_pressure for row in rows])
    measured = np.array([row.optical for row in rows])
    card = basis(temperatures,pressures)
    scale = np.sqrt(np.sum(card**2,axis=0)/len(rows))
    if np.any(scale<=1e-9):
        raise InputError('The available independent taps do not span the thermal and pressure response.')
    reported = np.array([one.optical_sd for one in rows])
    floor = 1.4e-5 if kind=='lifetime' else .00052
    weight = 1./np.maximum(reported,floor)
    robust = np.ones(len(rows))
    for _ in range(5):
        adopted = weight*np.sqrt(robust)
        design = card/scale*adopted[:,None]
        singular = np.linalg.svd(design,compute_uv=False)
        if singular[-1]<=singular[0]*1e-6:
            raise InputError('The original pressure and temperature references cannot identify all four physical coefficients.')
        fitted = np.linalg.lstsq(design,measured*adopted,rcond=None)[0]/scale
        residual = measured-card@fitted
        effective = weight*np.abs(residual)
        robust = 1./np.maximum(1.,effective/2.55)
    covariance = np.linalg.pinv((card.T*adopted**2)@card)*max(1.,float(np.sum((residual*adopted)**2))/max(1,len(rows)-4))
    return fitted,covariance,float(np.max(np.abs(residual))),float(singular[0]/singular[-1])


def _validation_passes(held,coefficients,bounds):
    reported = []
    for one in held:
        thermal = one.temperature-REFERENCE_TEMPERATURE_C
        slope = coefficients[2]+coefficients[3]*thermal
        valid = one.oxygen_fraction>.004 and abs(slope)>1e-12
        optical_p = (one.optical-coefficients[0]-coefficients[1]*thermal)/slope if valid else None
        total_p = optical_p/one.oxygen_fraction if valid else None
        residual = float(abs(total_p-one.tap.pressure_kpa)) if valid else None
        reported.append(one.public()|{'predicted_pressure_kpa':float(total_p) if valid else None,
                                      'absolute_independent_pressure_error_kpa':residual,
                 'reference_inside_original_temperature_domain':bounds[0]<=one.temperature<=bounds[1]})
    return tuple(reported)


def calibrate(capture,options,method='lifetime'):
    source,excluded = observations(capture,options,method)
    requested = options.get('withhold_state')
    if requested is not None:
        capture.state(requested)
    training = tuple(row for row in source if row.tap.role=='training' and row.tap.state!=requested)
    independent = tuple(row for row in source if row.tap.role=='witness' or row.tap.state==requested)
    if not independent:
        raise InputError('A calibrated pressure result requires separately recorded qualified verification gauges.')
    coefficient,covariance,residual,condition = _bounded_fit(training,method)
    bounds = _physical_domain(training)
    for t, p in product(bounds[:2],bounds[2:]):
        if coefficient[2]+coefficient[3]*(t-REFERENCE_TEMPERATURE_C)<=1e-8 or float(basis(t,p) @ coefficient)<=0:
            raise InputError('The qualified gauge domain does not give a strictly increasing positive oxygen quench response.')
    rows = _validation_passes(independent,coefficient,bounds)
    return ReferenceModel(method,coefficient,covariance,bounds,residual,condition,training,independent,excluded,rows)


def local_receipt(model,condition,pressure,point):
    col,row = point
    t = condition.temperature.read(col,row)
    f = condition.oxygen.read(col,row)
    return {'native_column_row':[col,row],'independent_thermometer':t,'independent_gas_fraction':f,
            'pressure_fit_source':model.method,'native_pressure_kpa':float(pressure[row,col]) if np.isfinite(pressure[row,col]) else None}
