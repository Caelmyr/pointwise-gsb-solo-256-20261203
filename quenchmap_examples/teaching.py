"""Program-generated optical observations from inert transparent chamber teaching fixtures."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import exp

import numpy as np

from quenchmap.native import InputError, build_capture


HEIGHT,WIDTH = 42,60
ROW,COL = np.indices((HEIGHT,WIDTH),dtype=float)
STARTS = (.5,5.,10.,18.,29.,42.,56.)
WIDTHS = (3.8,4.3,4.1,3.9,4.7,4.0,4.7)
DECLARED_SENSOR = {'adc_ceiling_adu':16383,'read_noise_adu':3.8,'gain_e_per_adu':1.,
                   'temperature_sd_c':.11,'oxygen_sd':.0009,'pixel_pitch_mm':.85}
STANDARD_SITE = (30,22)


@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    field: str
    seed: int
    nonce: int
    variant: str = 'baseline'


SCENES = {one.key:one for one in (
    Scene('calibration','Pressure standards · independent true gauge steps','pressure-bench',173,30500,'calibration'),
    Scene('panel','Three sealed cells · reference panel','chamber-panel',219,31600),
    Scene('panel-return','Three sealed cells · independent pressure return','chamber-panel',267,32800,'return'),
    Scene('oxygen-ratio','Equal oxygen pressure · two actual total pressures','chamber-mixtures',335,34200,'mixture'),
    Scene('oxygen-missing','Equal oxygen pressure · one covered composition map','chamber-mixtures',373,35600,'mixture-absent'),
    Scene('heated','Warm sealed cells · independently measured temperature','chamber-panel',419,36900,'heated'),
    Scene('spectral-aging','Same pressure · dimmed film and separate reference channel','chamber-panel',487,38200,'aged'),
    Scene('clocked','Independent reference tap · actual pressure step','clocked-cell',543,39800,'transient'),
    Scene('slow-return','Independent tap · slower luminescent coating','clocked-cell',589,41500,'slowed'),
    Scene('bounds','Partial original cover · one clipped region','chamber-panel',634,42900,'masked'),
)}


def samples():
    return [{'id':one.key,'title':one.title,'kind':'Synthetic inert chamber observation'} for one in SCENES.values()]


def _finite_average(rate,start,width):
    integral = -np.expm1(-rate*width)/(rate*width)
    return np.exp(-rate*start)*integral


def _inverse_lifetime(pressure,fraction,temp):
    hot=temp-24.
    partial=pressure*fraction
    return .015+.00038*hot+(.00152+.000019*hot)*partial


def _spatial_heat():
    return 24. + .55*np.sin(COL/12.) + .38*np.cos(ROW/11.)


def _panel(scene):
    base = np.where(COL<20,34.,np.where(COL<41,55.,80.))
    oxygen = np.full(COL.shape,.21)
    temp = _spatial_heat()
    if scene.variant=='return':
        base = np.where(COL<20,34.,np.where(COL<41,61.,80.))
        temp += .8
    if scene.variant in ('mixture','mixture-absent'):
        base = np.where(COL<29,55.,88.846153846)
        oxygen = np.where(COL<29,.21,.13)
    if scene.variant=='heated':
        temp += 5.8*np.exp(-((COL-45)/17.)**2) - 2.1*(ROW<17)
    return base,oxygen,temp


@dataclass(frozen=True)
class Sample:
    key: str
    label: str
    t: float
    pressure: np.ndarray
    optical_pressure: np.ndarray
    oxygen: np.ndarray
    thermal: np.ndarray
    dose: float
    bleed_factor: float
    taps: tuple


def _thermal_reference(key,label,time,pressure,temperature,tap_role,dose=1.):
    plate = np.full(COL.shape,pressure)
    oxygen = np.full(COL.shape,.21)
    thermal = np.full(COL.shape,temperature)
    return Sample(key,label,time,plate,plate,oxygen,thermal,dose,1.,((STANDARD_SITE,pressure,tap_role),))


def _standards():
    parts = []
    for i,(pressure,temp) in enumerate(product((22.,42.,65.,87.),(19.,24.,31.))):
        parts.append(_thermal_reference(f'train-{i+1}',f'Gauge {pressure:g} kPa · {temp:g} C',8.+i*2.,pressure,temp,'training',.95+(i%4)*.035))
    parts.append(_thermal_reference('independent-52','Independent gauge 52 kPa · 27 C',33.,52.,27.,'witness',1.12))
    return parts


def _timed_scene(scene):
    lag = .24 if scene.variant=='transient' else .56
    for i,tick in enumerate((0.,.06,.12,.24,.48,.96,1.44,1.8)):
        pressure = 68. if tick>=.06 else 36.
        effective = 36.+32.*(1.-exp(-max(tick-.06,0.)/lag))
        physical = np.full(COL.shape,pressure)
        optical = np.full(COL.shape,effective)
        if tick>=.48:
            optical = np.where(COL>=39,36.+32.*(1.-exp(-max(tick-.06,0.)/(lag*1.4))),optical)
        yield Sample(f'tick-{i}',f'Actual pressure clock {tick:g} s',1.+tick,physical,optical,
                     np.full(COL.shape,.21),_spatial_heat(),.98+i%3*.018,1.,(((15,20),pressure,'monitor'),((46,20),pressure,'monitor')))


def _sample_states(scene):
    if scene.variant=='calibration':
        return _standards()
    if scene.variant in ('transient','slowed'):
        return list(_timed_scene(scene)) + _standards()
    pressure,oxygen,temp = _panel(scene)
    taper = .86 if scene.variant=='aged' else 1.
    taps = tuple(((col,22),float(pressure[22,col]),'monitor') for col in (10,31,50))
    return [Sample('measurement','Current optical pressure measurement',1.,pressure,pressure,oxygen,temp,
                   1.21 if scene.variant in ('return','aged') else .96,taper,taps)] + _standards()


def _detector(rand):
    gain = .98+.06*np.cos(COL/8.)+.041*np.sin(ROW/12.)+rand.normal(0,.007,COL.shape)
    offset = 61.+2.7*np.cos(COL/11.)+2.1*np.sin(ROW/9.)
    return gain,offset


def _read(rand,det,offset,values):
    target = np.maximum(np.asarray(values)*det,0.)
    adc = offset+rand.poisson(target)+rand.normal(0,DECLARED_SENSOR['read_noise_adu'],target.shape)
    return np.uint16(np.rint(np.clip(adc,0,DECLARED_SENSOR['adc_ceiling_adu'])))


def _mask(shape=COL.shape):
    value = np.ones(shape,dtype=np.uint8)
    value[4,3]=0
    value[15,53]=0
    return value


def _original_sources(rand,scene, states, gain, offset):
    batch = {k:[] for k in ('gates','red','reference','temperature','oxygen','dark','flat')}
    supports = {k:[] for k in batch}
    headers,gates,gauges = [],[],[]
    brightness = (7040+600*np.cos(COL/9.)+640*np.sin(ROW/10.))
    brightness_ref = 4510.+210*np.sin(COL/9.)
    for ordinal,state in enumerate(states):
        source_rate = _inverse_lifetime(state.optical_pressure,state.oxygen,state.thermal)
        aged = np.where((COL>=23)&(COL<48),state.bleed_factor,1.)
        teach = state.key.startswith('train') or state.key.startswith('independent')
        for index,(start,width) in enumerate(zip(STARTS,WIDTHS)):
            gain_hint = .975+.016*((index+ordinal)%4)
            dose = state.dose*gain_hint
            clean = brightness*dose*aged*_finite_average(source_rate,start,width)
            available = _mask()
            if not teach and scene.variant=='masked':
                if index>=3:
                    available[8:20,16:31] = 0
                if index==1:
                    clean[29:36,2:14] = 27000.
            if not teach and scene.variant!='mixture' and index==4:
                available[24:26,37:42]=0
            batch['gates'].append(_read(rand,gain,offset,clean))
            supports['gates'].append(available)
            gates.append({'state':state.key,'counter':scene.nonce+len(gates),'start_us':start,'stop_us':start+width,
                          'time_s':state.t+.00065*index,'dose':dose})
        red_ms = 1.+.15*(ordinal%2)
        ref_ms = .91+.10*(ordinal%2)
        excitation = brightness_ref*state.dose*(1.+.025*np.cos(ROW/11.))
        red = excitation*.028*aged/source_rate
        reference = excitation
        temp = state.thermal + rand.normal(0,.079,COL.shape)
        oxygen = state.oxygen + rand.normal(0,.00047,COL.shape)
        batch['temperature'].append(temp.astype(np.float64))
        batch['oxygen'].append(oxygen.astype(np.float64))
        batch['red'].append(_read(rand,gain,offset,red*red_ms))
        batch['reference'].append(_read(rand,gain,offset,reference*ref_ms))
        for family in ('temperature','oxygen','red','reference'):
            cover = _mask()
            if not teach and scene.variant=='mixture-absent' and family=='oxygen':
                cover[:,29:] = 0
            if not teach and scene.variant=='heated' and family=='temperature':
                cover[6:12,41:53]=0
            if not teach and scene.variant=='return' and family in ('temperature','reference'):
                cover[10:15,44:55]=0
            supports[family].append(cover)
        headers.append({'id':state.key,'label':state.label,'time_s':state.t,'temperature_time_s':state.t+.002,
                      'oxygen_time_s':state.t+.0015,'red_time_s':state.t+.001,'reference_time_s':state.t+.0015,
                      'red_exposure_ms':red_ms,'reference_exposure_ms':ref_ms,'independent_dose':state.dose})
        for k,(point,physical,role) in enumerate(state.taps):
            gauges.append({'id':f'tap-{k+1}','state':state.key,'pixel':list(point),'absolute_kpa':float(physical+rand.normal(0,.027)),
                           'sd_kpa':.065,'time_s':state.t+.0011,'role':role})
    for index in range(7):
        for key,value in (('dark',np.zeros(COL.shape)),('flat',np.full(COL.shape,2300.)+15*(index%2))):
            batch[key].append(_read(rand,gain,offset,value))
            supports[key].append(_mask())
    return ({k:np.stack(value) for k,value in batch.items()}
            | {k+'_support':np.stack(value) for k,value in supports.items()}),headers,gates,gauges


@lru_cache(maxsize=3)
def capture_bytes(which):
    if which not in SCENES:
        raise InputError('Choose a labelled interactive inert teaching chamber sample.')
    request = SCENES[which]
    rng = np.random.default_rng(request.seed)
    gain,offset = _detector(rng)
    fields,states,gates,pressure = _original_sources(rng,request,_sample_states(request),gain,offset)
    return build_capture({'title':request.title,'kind':'Synthetic inert chamber observation','visit':request.key,
                          'field_id':request.field,'film_id':'inert-blue-7','reference_clock':'bench-clock-a',
                          'origins':'Independent procedural camera counts, original support masks, temperature grids, oxygen fractions and certified gauge-pressure samples. Inert teaching cells only.',
                          'states':states,'gates':gates,'pressure_taps':pressure,'sensor':DECLARED_SENSOR},fields)
