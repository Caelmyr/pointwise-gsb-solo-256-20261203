"""Finite original gate fitting for the film's pressure-sensitive inverse lifetime."""

from dataclasses import dataclass

import numpy as np

from .detector import observe
from .layers import Reason, mark
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class FitSettings:
    rate_min: float
    rate_max: float
    minimum_signal: float
    minimum_gates: int
    minimum_span_us: float
    maximum_error: float
    loop: int

    @classmethod
    def read(cls, options):
        minimum = float_value(options.get('minimum_decay_rate_us',.004),'Minimum inverse lifetime in per microsecond',.00001,1.5)
        maximum = float_value(options.get('maximum_decay_rate_us',.12),'Maximum inverse lifetime in per microsecond',minimum+.0001,4.0)
        return cls(minimum,maximum,float_value(options.get('minimum_initial_photons',55.),'Minimum normalized starting photon level',0.,1e5),
                   int_value(options.get('minimum_original_gates',4),'Minimum independent decay gates',3,30),
                   float_value(options.get('minimum_original_gate_span_us',15.),'Minimum supported observation span in microseconds',.05,50000),
                   float_value(options.get('maximum_normalized_decay_error',3.8),'Maximum reduced photon residual',.4,25.),
                   int_value(options.get('decay_fitting_iterations',5),'Bounded decay refinement steps',3,12))


@dataclass(frozen=True)
class Bank:
    records: tuple
    values: np.ndarray
    valid: np.ndarray
    variance: np.ndarray
    flags: np.ndarray
    subset_state: object

    @property
    def opens(self):
        return np.array([row.start_us for _,row in self.records])[:,None,None]

    @property
    def widths(self):
        return np.array([row.width_us for _,row in self.records])[:,None,None]


def original_bank(capture,camera,key=None,allow=None):
    _,state = capture.state(key)
    expected = capture.state_gates(state.key)
    if allow is not None:
        chosen = frozenset(allow)
        expected = tuple(pair for pair in expected if pair[0] in chosen)
    if not 3<=len(expected)<=72:
        raise InputError('At least three and at most 72 independent optical gates are required for this measured state.')
    rows = [observe(capture,camera,index) for index,_ in expected]
    optical = np.stack([row.value for row in rows])
    keep = np.stack([row.valid for row in rows])
    weights = np.stack([row.variance for row in rows])
    flags = np.bitwise_or.reduce(np.stack([row.flags for row in rows]),axis=0)
    return Bank(expected,optical,keep,weights,flags,state)


def finite_kernel(rate,start,width):
    z = width*rate
    return np.exp(-rate*start)*(-np.expm1(-z))/z


def kernel_with_derivative(rate,start,width):
    z = width*rate
    with_integral = -np.expm1(-z)
    value = np.exp(-rate*start) * with_integral / z
    logarithm_slope = -start + np.divide(width,np.expm1(np.minimum(z,700.)),out=np.zeros_like(z),where=z<700.) - 1./rate
    return value,value*logarithm_slope


def _slope_initial(bank,lower,upper):
    center = bank.opens+.5*bank.widths
    y = np.log(np.maximum(np.where(bank.valid,bank.values,1.),1.))
    n = bank.valid.sum(axis=0)
    x1 = np.sum(bank.valid*center,axis=0)
    x2 = np.sum(bank.valid*center**2,axis=0)
    y1 = np.sum(bank.valid*y,axis=0)
    xy = np.sum(bank.valid*y*center,axis=0)
    vec = n*x2-x1**2
    slope = np.divide(x1*y1-n*xy,vec,out=np.full(n.shape,(lower+upper)/2),where=vec>1e-6)
    return np.clip(slope,lower,upper)


def _amplitude(basis,values,weights):
    curvature = np.sum(weights*basis*basis,axis=0)
    motion = np.sum(weights*basis*values,axis=0)
    estimate = np.divide(motion,curvature,out=np.zeros(curvature.shape),where=curvature>1e-10)
    return np.maximum(estimate,0.),curvature


def _weighted_prediction(rate,bank,values,weights):
    basis,derivative = kernel_with_derivative(rate[None,...],bank.opens,bank.widths)
    amp,information = _amplitude(basis,values,weights)
    residual = values-amp*basis
    first = np.sum(weights*derivative*basis,axis=0)
    scale = np.divide(first,information,out=np.zeros_like(first),where=information>0)
    free = amp*(derivative-basis*scale)
    shape_information = np.sum(weights*free**2,axis=0)
    score = np.sum(weights*residual**2,axis=0)
    return amp,residual,free,shape_information,score


def _domain(bank,config):
    minimum = np.min(np.where(bank.valid,bank.opens,np.inf),axis=0)
    maximum = np.max(np.where(bank.valid,bank.opens+bank.widths,-np.inf),axis=0)
    count = bank.valid.sum(axis=0)
    retained = (count>=config.minimum_gates)&((maximum-minimum)>=config.minimum_span_us)
    return retained,count,np.where(count>0,maximum-minimum,0.)


def _refine(bank,indices,configuration):
    active = bank.valid&indices[None,...]
    exact = np.where(active,bank.values,0.)
    weights = np.divide(1.,np.maximum(bank.variance,1.),out=np.zeros_like(bank.variance),where=active)
    rate = _slope_initial(bank,configuration.rate_min,configuration.rate_max)
    for _ in range(configuration.loop):
        amp,residual,jacobian,shape_hessian,previous = _weighted_prediction(rate,bank,exact,weights)
        derivative = np.sum(weights*residual*jacobian,axis=0)
        step = np.divide(derivative,shape_hessian,out=np.zeros(rate.shape),where=shape_hessian>1e-12)
        step = np.clip(step,-.035,.035)
        best = rate
        for discount in (1.,.5,.18):
            choice = np.clip(rate+discount*step,configuration.rate_min,configuration.rate_max)
            proposed = _weighted_prediction(choice,bank,exact,weights)[-1]
            advance = proposed<previous
            best = np.where(advance,choice,best)
            previous = np.where(advance,proposed,previous)
        rate = best
    amplitude,residual,jacobian,inf,loss = _weighted_prediction(rate,bank,exact,weights)
    return rate,amplitude,inf,loss


@dataclass(frozen=True)
class Decay:
    inverse_us: np.ndarray
    amplitude: np.ndarray
    rate_sd: np.ndarray
    standardized_error: np.ndarray
    support_count: np.ndarray
    delay_span: np.ndarray
    flags: np.ndarray
    bank: Bank

    @property
    def valid(self):
        return self.flags==0

    @property
    def lifetime_us(self):
        return 1./self.inverse_us

    def point(self,x,y):
        values = []
        for i,(_,gate) in enumerate(self.bank.records):
            observed = bool(self.bank.valid[i,y,x])
            model=finite_kernel(self.inverse_us[y,x],gate.start_us,gate.width_us)*self.amplitude[y,x]
            values.append(gate.public()|{'calibrated_count':float(self.bank.values[i,y,x]) if observed else None,
                                        'model_count':float(model) if self.valid[y,x] else None,'original_available':observed})
        return {'native_column_row':[x,y],'original_finite_gate_trace':values,
                'inverse_lifetime_us':float(self.inverse_us[y,x]) if self.valid[y,x] else None,
                'lifetime_us':float(self.lifetime_us[y,x]) if self.valid[y,x] else None}


def fit(capture,camera,options,state=None,allow=None):
    choice = state if state is not None else options.get('state')
    bank = original_bank(capture,camera,choice,allow)
    limits = FitSettings.read(options)
    region,count,span = _domain(bank,limits)
    rate,amplitude,information,loss = _refine(bank,region,limits)
    norm = np.sqrt(loss/np.maximum(count-2,1))
    sigma = np.sqrt(np.divide(np.maximum(norm,1.)**2,information,out=np.full(rate.shape,np.inf),where=information>1e-12))
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~region,Reason.PARTNER_MISSING)
    flags[~region] |= bank.flags[~region]
    mark(flags,region&(amplitude<limits.minimum_signal),Reason.LOW_OPEN_SIGNAL)
    mark(flags,region&(norm>limits.maximum_error),Reason.INCONSISTENT_CONTACT)
    mark(flags,region&((rate<=limits.rate_min+1e-8)|(rate>=limits.rate_max-1e-8)),Reason.PHYSICAL_RANGE)
    mark(flags,region&~np.isfinite(sigma),Reason.UNRESOLVED_GEOMETRY)
    return Decay(rate,amplitude,sigma,norm,count,span,flags,bank)
