"""Native optical pressure workbench and repeatable establishment of measurement evidence."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import analysis_tools, calibration, decay, detector, environment, pressure, repeat, time_response
from .geometry import Box
from .layers import ENGINE, Analysis, Layer, Reason, mark
from .native import InputError, float_value, int_value, object_value, points


def raster(identity, title, unit, values, flags=None, palette='sequential', bounds=None):
    loaded = np.asarray(values, dtype=float)
    if flags is None:
        flags = np.zeros(loaded.shape, dtype=np.uint16)
    else:
        flags = np.array(flags, dtype=np.uint16,copy=True)
    mark(flags,~np.isfinite(loaded),Reason.CONTACT_UNWITNESSED)
    valid = loaded[flags==0]
    if bounds is None:
        bounds = tuple(float(value) for value in np.quantile(valid,[.015,.985])) if valid.size else (0.,1.)
        if bounds[1]-bounds[0]<1e-12:
            mid = bounds[0]
            bounds = (mid-.5,mid+.5)
    return Layer.build(identity,title,unit,palette,loaded,flags,bounds)


def bounds_flags(capture, settings):
    area = Box.parse(settings.get('roi'),capture.shape)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~area.mask(capture.shape),Reason.OUTSIDE_REGION)
    return area,flags


def brief(name, reading, unit):
    return {'label':name,'value':reading,'unit':unit}


def raw_capture(capture, options, other):
    family = options.get('family','gates')
    source = capture.array(family)
    if source is None:
        raise InputError('Choose a physically observed optical or independent sensor channel.')
    index = int_value(options.get('frame',0),'Original frame index',0,len(source)-1)
    raw,guard = capture.frame(index,family)
    extent,base = bounds_flags(capture,options)
    flags = base.copy()
    mark(flags,~guard,Reason.MISSING_FRAME)
    units = {'temperature':'°C','oxygen':'fraction'}
    unit = units.get(family,'ADU')
    ceiling = int(np.count_nonzero(guard&(raw>=capture.sensor['adc_ceiling_adu']))) if family not in units else None
    x,y = points(options.get('point',[(extent.left+extent.right)//2,(extent.top+extent.bottom)//2]),capture.shape)
    return (raster('native-counts','Original detector or separate sensor numeric plane',unit,raw,flags,'gray'),
            raster('physical-support','Independently retained original support','observed',guard,base,'zones',(0,1))),{
        'primary_metric':brief('Native pixels with original coverage',int(np.count_nonzero(flags==0)),'px'),
        'actual_original_clock':capture.clock(family,index),'actual_adc_clip_pixels':ceiling,
        'native_selected_pixel':{'coordinate':[x,y],'original_value':float(raw[y,x]),'observed':bool(guard[y,x]),'unit':unit},
        'separate_original_gauge_readings':[tap.public() for tap in capture.taps if tap.state==capture.clock(family,index).get('state')],
    }


def native_detector(capture, options, other):
    correction = detector.calibrate(capture,options)
    _,base = bounds_flags(capture,options)
    dark,flat = base.copy(),base.copy()
    mark(dark,~correction.dark_support,Reason.MISSING_DARK)
    mark(flat,~correction.flat_support,Reason.MISSING_OPEN)
    layers = (
        raster('dark-offset','Independent covered camera level','ADU',correction.dark,dark),
        raster('flat-gain','Independent relative camera gain','ratio',correction.gain,flat),
        raster('dark-variation','Independent dark robust read dispersion','ADU',correction.dark_std,dark),
        raster('flat-observation-count','Number of true flat exposures used','frames',correction.flat_count,base,'magnitude'),
    )
    return layers,{'primary_metric':brief('Detector pixels with independent dark and flat',int(np.count_nonzero((dark|flat)==0)),'px'),
        'dark_frame_count':len(capture.array('dark')),'flat_frame_count':len(capture.array('flat')),
        'reported_photon_conversion_e_adu':correction.gain_e_per_adu,'sensor_clip_level_adu':correction.ceiling}


def coating_decay(capture, options, other):
    camera = detector.calibrate(capture,options)
    fitted = decay.fit(capture,camera,options)
    area,base = bounds_flags(capture,options)
    flags = fitted.flags|base
    x,y = points(options.get('point',[(area.left+area.right)//2,(area.top+area.bottom)//2]),capture.shape)
    valid = flags==0
    views = (
        raster('quenching-rate','Fitted optical inverse lifetime','1/µs',fitted.inverse_us,flags),
        raster('optical-lifetime','Detector-gate integrated lifetime','µs',fitted.lifetime_us,flags),
        raster('initial-count','Fitted zero-delay light per unit excitation','counts',fitted.amplitude,flags),
        raster('optical-error','Weighted gate-model departure','sigma',fitted.standardized_error,flags),
        raster('retained-gates','Actual usable original gate count','gates',fitted.support_count,base,'magnitude'),
        raster('delay-span','Duration from first to last observed shutter','µs',fitted.delay_span,base),
    )
    return views,{'primary_metric':brief('Median inverse luminescence lifetime',float(np.median(fitted.inverse_us[valid])) if valid.any() else None,'1/µs'),
                 'fitted_frame_state':fitted.bank.subset_state.public(),'least_squares_gate_integrals_use_original_start_and_stop':True,
                 'qualified_pixels':int(valid.sum()),'native_point':fitted.point(x,y)}


def pressure_calibration(capture, options, other):
    reference = other or capture
    method = pressure.accepted_method(options)
    fit = calibration.calibrate(reference,options,method)
    x,y = points(options.get('point',[reference.shape[1]//2,reference.shape[0]//2]),reference.shape)
    gauge = fit.held[0]
    controlled = environment.at_state(reference,options,gauge.tap.state)
    test = calibration.read_response(reference,detector.calibrate(reference,options),options,gauge.tap.state,method)
    box,base = bounds_flags(reference,options)
    pp = fit.partial(test.values,controlled.temperature.values)
    can = test.valid&controlled.temperature.valid&controlled.oxygen.valid&(controlled.oxygen.values>.004)
    candidate = np.divide(pp,controlled.oxygen.values,out=np.zeros(reference.shape),where=can)
    flags = base|test.derived.flags|controlled.temperature.flags|controlled.oxygen.flags
    mark(flags,~can,Reason.CALIBRATION_LIMIT)
    layers = (
        raster('held-gauge-pressure','Optical absolute pressure at the independently held gauge','kPa',candidate,flags),
        raster('held-temperature','Independent original film thermometer','°C',controlled.temperature.values,base|controlled.temperature.flags),
        raster('held-pressure-error','Estimated pressure minus independently gauged pressure','kPa',candidate-gauge.tap.pressure_kpa,flags,'diverging'),
    )
    error = max((row['absolute_independent_pressure_error_kpa'] for row in fit.rerun if row['absolute_independent_pressure_error_kpa'] is not None),default=None)
    return layers, fit.public()|{'primary_metric':brief('Maximum actual independent gauge error',error,'kPa'),
        'selected_calibration_origin_sha256':reference.input_hash,'holdout_pressure_supported_pixels':int(np.count_nonzero(flags==0)),
        'selected_result_datum':calibration.local_receipt(fit,controlled,np.where(flags==0,candidate,np.nan),(x,y)),
        'calibration_plot_layer_on_independent_reference_image':True,'native_independent_region':box.as_list()}


def absolute_layers(output,base):
    flags = output.flags|base
    partial = output.partial_flags|base
    return (
        raster('absolute-pressure','Absolute pressure in the gas chamber','kPa',output.absolute_kpa,flags),
        raster('oxygen-pressure','Optical oxygen partial pressure','kPa',output.oxygen_kpa,partial),
        raster('absolute-uncertainty','Conditional absolute-pressure uncertainty','kPa',output.total_sd,flags),
        raster('film-thermometer','Independent original film temperature','°C',output.thermal_input,output.environment.temperature.flags|base),
        raster('oxygen-fraction','Independent oxygen mole fraction','fraction',output.oxygen_fraction,output.environment.oxygen.flags|base),
    )


def absolute_pressure(capture, options, other):
    output = pressure.measurement(capture,options,other)
    area,base = bounds_flags(capture,options)
    report = output.public(area.mask(capture.shape))
    x,y = points(options.get('point',[(area.left+area.right)//2,(area.top+area.bottom)//2]),capture.shape)
    return absolute_layers(output,base),report|{'primary_metric':brief('Median qualified absolute chamber pressure',report['absolute_pressure_median_kpa'],'kPa'),
                    'native_pressure':output.at(x,y),'nearest_independent_gauge':_closest_gauge(capture,output.environment.state,(x,y))}


def _closest_gauge(capture,state,point):
    gauge = environment.nearest_tap(capture,state.key,point)
    return gauge.public() if gauge else None


def partial_absolute(capture, options, other):
    output = pressure.measurement(capture,options,other)
    area,base = bounds_flags(capture,options)
    partial_only = output.partial_valid&~output.valid
    codes = np.select((output.valid,partial_only),(2,1),default=0)
    x,y = points(options.get('point',[(area.left+area.right)//2,(area.top+area.bottom)//2]),capture.shape)
    report = output.public(area.mask(capture.shape))
    return (raster('pressure-authority','Gas pressure permission from independent oxygen','class',codes,base,'zones',(0,2)),
            raster('oxygen-partial','Measured oxygen partial pressure','kPa',output.oxygen_kpa,output.partial_flags|base),
            raster('absolute-pressure','Absolute pressure only with actual oxygen fraction','kPa',output.absolute_kpa,output.flags|base),
            raster('independent-fraction','Original oxygen ratio grid','fraction',output.oxygen_fraction,output.environment.oxygen.flags|base)),report|{
        'primary_metric':brief('Pixels with oxygen pressure but unresolved absolute pressure',report['only_oxygen_partial_pixels'],'px'),
        'physical_report_codes':{'0':'No qualified optical result','1':'Oxygen pressure only','2':'Absolute pressure independently supported'},
        'native_pressure':output.at(x,y)}


def independent_colour(capture, options, other):
    life,color,delta,codes,valid,details = pressure.compare_colour(capture,options,other)
    _,base = bounds_flags(capture,options)
    one,two = life.flags|base,color.flags|base
    layers = (
        raster('channel-receipt','Independent pressure-channel evidence','class',codes,base,'zones',(0,4)),
        raster('lifetime-pressure','Lifetime-derived optical pressure','kPa',life.absolute_kpa,one),
        raster('dual-colour-pressure','Two-colour optical pressure','kPa',color.absolute_kpa,two),
        raster('coating-disagreement','Two-colour pressure minus lifetime pressure','kPa',delta,one|two,'diverging'),
        raster('raw-ratio','Independently measured reference-to-red optical ratio','ratio',color.response.values,color.response.derived.flags|base),
    )
    return layers,details|{'primary_metric':brief('Pixels with measured optical pressure disagreement',details['channel_disagreement_pixels'],'px')}


def thermal_effect(capture, options, other):
    measured,benchmark,delta,keep,report = pressure.thermal_sensitivity(capture,options,other)
    _,base = bounds_flags(capture,options)
    output = (
        raster('thermal-pressure-difference','Measured-temperature minus fixed-temperature pressure','kPa',delta,
                  measured.flags|benchmark.flags|base,'diverging'),
        raster('raw-film-temperature','Independent native film temperature','°C',measured.thermal_input,
                  measured.environment.temperature.flags|base),
        raster('absolute-pressure','Independent-temperature-confirmed pressure','kPa',measured.absolute_kpa,measured.flags|base),
        raster('fixed-temperature-pressure','Pressure using diagnostic fixed temperature','kPa',benchmark.absolute_kpa,benchmark.flags|base),
    )
    return output,report|{'primary_metric':brief('Pressure pixels with significant temperature correction',
                                                 report['independent_thermometer_correction_required_pixels'],'px')}


def transient(capture, options, other):
    fit = time_response.measure(capture,options,other)
    _,base = bounds_flags(capture,options)
    flags = fit.flags|base
    layers = (
        raster('coating-time','Fitted film pressure response lag','s',fit.lag_s,flags),
        raster('film-delay-error','Optical transient model residual','sigma',fit.residual,flags),
        raster('timing-bracket-choice','Compatible candidate step time','s',fit.edge_s,flags),
        raster('native-observed-samples','Actual observed optical pressure samples','states',fit.sample_count,base,'magnitude'),
        raster('largest-true-disagreement','Maximum film versus synchronized true tap pressure','kPa',fit.maximum_disequilibrium,flags),
    )
    station = fit.summary['temporal_native_station']
    return layers,fit.summary|{'primary_metric':brief('Optical lag at original station',station['fitted_lag_s'] if station else None,'s')}


def independent_return(capture, options, other):
    outcome = repeat.physical_reconcile(capture,other,options)
    _,base = bounds_flags(capture,options)
    shown = (
        raster('repeat-receipt','Independent pressure original return status','class',outcome.codes,base,'zones',(0,5)),
        raster('repeat-pressure-difference','Independently measured pressure change','kPa',outcome.difference,outcome.total_flags,'diverging'),
        raster('repeat-oxygen-difference','Independent oxygen partial pressure change','kPa',outcome.partial_difference,outcome.partial_flags,'diverging'),
        raster('repeat-temperature-difference','Independent thermometer difference','°C',outcome.thermal_difference,outcome.temp_flags,'diverging'),
        raster('first-pressure','First native absolute pressure','kPa',outcome.first.absolute_kpa,outcome.first.flags|base),
        raster('other-pressure','Independent original return pressure','kPa',outcome.subsequent.absolute_kpa,outcome.subsequent.flags|base),
    )
    return shown,outcome.report|{'primary_metric':brief('Pixels with independently measured pressure change',outcome.report['pressure_changed_pixels'],'px')}


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    description: str
    run: object
    second: str='none'


OPERATIONS = MappingProxyType({
    'original':Operation('Read original coating exposure','Native','Inspect actual optical or independent sensor codes and support.',raw_capture),
    'detector':Operation('Exact dark and flat correction','Native','Read separately observed camera offsets, response and original coverage.',native_detector),
    'decay':Operation('Estimate coating quench rate','Optics','Fit the actual gated luminescence count and read its native optical quality.',coating_decay),
    'calibration':Operation('Fit pressure calibration from gauges','Pressure','Measure independent real pressure gauge, thermometer and composition data.',pressure_calibration,'optional'),
    'pressure':Operation('Absolute chamber pressure','Pressure','Use the independent gas fraction and thermometer to qualify calibrated absolute pressure.',absolute_pressure,'optional'),
    'partial':Operation('Separate oxygen and total pressure','Pressure','Keep oxygen pressure distinct where absolute pressure needs more evidence.',partial_absolute,'optional'),
    'colour':Operation('Independent two-colour pressure witness','Verify','Compare an independent light-reference ratio with the fitted gated pressure.',independent_colour,'optional'),
    'thermal':Operation('Pressure sensitivity to film temperature','Verify','Measure the pressure difference caused by assuming fixed film temperature.',thermal_effect,'optional'),
    'transient':Operation('Pressure transient versus film lag','Motion','Use a separate physical pressure gauge clock to distinguish actual pressure from coating lag.',transient,'optional'),
    'repeat':Operation('Independently read returned chamber pressure','Verify','Fit two actual pressure images independently on the same chamber grid.',independent_return,'required'),
    **{key:Operation(*value) for key,value in analysis_tools.build(raster,brief,bounds_flags).items()},
})


def public_operations():
    return [{'id':key,'name':tool.title,'category':tool.group,'description':tool.description,'second':tool.second}
            for key,tool in OPERATIONS.items()]


def measure(operation,capture,options,other=None):
    settings = object_value(options,'Measurement settings')
    actual = OPERATIONS.get(operation)
    if actual is None:
        raise InputError('Choose a normal optical gas-pressure operation.')
    if (actual.second=='none' and other is not None) or (actual.second=='required' and other is None):
        raise InputError('The selected operation needs the declared separate original selection.')
    if other is not None and capture.input_hash==other.input_hash:
        raise InputError('An independent pressure source must have different actual original bytes.')
    maps,report = actual.run(capture,settings,other)
    originals = (capture,other) if other is not None else (capture,)
    return Analysis(operation,ENGINE,tuple(one.input_hash for one in originals),settings,
                    {'title':actual.title,'synthetic_when_declared':True,'raw_pressure_units':'kPa',
                     'acquisition_provenance':[one.public() for one in originals]}|report,tuple(maps))
