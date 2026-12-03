"""Keep gas composition, total pressure and oxygen partial pressure as distinct evidence."""

from dataclasses import dataclass

import numpy as np

from . import environment, pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class PressureInterval:
    lower: np.ndarray
    upper: np.ndarray
    oxygen_lower: np.ndarray
    oxygen_upper: np.ndarray
    flags: np.ndarray
    comparison_class: np.ndarray
    report: dict


def guaranteed_interval(capture,options,reference=None):
    measured = pressure.measurement(capture,options,reference)
    active = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    k = float_value(options.get('confidence_sigma',2.),'Conditional optical standard-deviation multiplier',.5,7.)
    oxygen_partial = measured.oxygen_kpa
    o_low = np.maximum(0.,oxygen_partial-k*measured.oxygen_sd)
    o_high = oxygen_partial+k*measured.oxygen_sd
    oxygen_ratio = measured.oxygen_fraction
    p_low = np.maximum(0.,oxygen_ratio-k*capture.sensor['oxygen_sd'])
    p_high = np.minimum(1.,oxygen_ratio+k*capture.sensor['oxygen_sd'])
    flags = measured.flags.copy()
    mark(flags,~active,Reason.OUTSIDE_REGION)
    mark(flags,p_low<=0.,Reason.CALIBRATION_LIMIT)
    allowed = flags==0
    low = np.divide(o_low,p_high,out=np.zeros(capture.shape),where=allowed)
    high = np.divide(o_high,p_low,out=np.zeros(capture.shape),where=allowed)
    floor = float_value(options.get('interval_accepted_minimum_kpa',25.),'Lower tested physical pressure limit',.01,240.)
    ceiling = float_value(options.get('interval_accepted_maximum_kpa',92.),'Upper tested physical pressure limit',floor+.01,250.)
    fits = allowed&(low>=floor)&(high<=ceiling)
    fails = allowed&((high<floor)|(low>ceiling))
    partial = measured.partial_valid&~allowed&active
    status = np.select((fits,fails,allowed&~fits&~fails,partial),(1,2,3,4),default=0)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    return PressureInterval(low,high,o_low,o_high,flags,status,{
        'whole_pressure_uncertainty_intervals':int(allowed.sum()),'independently_oxygen_only_intervals':int(partial.sum()),
        'entered_limit_kpa':[floor,ceiling],'interval_multiplier_sigma':k,'checked_intervals_inside_limits':int(fits.sum()),
        'fully_outside_limit_pixels':int(fails.sum()),'interval_ambiguous_across_limit_pixels':int(np.count_nonzero(status==3)),
        'interval_scope':'Componentwise conservative conditional interval for actual independent sensors and model.',
        'native_station':measured.at(x,y)|{'absolute_pressure_interval_kpa':[float(low[y,x]),float(high[y,x])] if allowed[y,x] else None,
                        'partial_pressure_interval_kpa':[float(o_low[y,x]),float(o_high[y,x])] if measured.partial_valid[y,x] else None,
                        'independent_oxygen_ratio_limits':[float(p_low[y,x]),float(p_high[y,x])] if measured.environment.oxygen.valid[y,x] else None},
        'status_values':{'0':'No qualified optical pressure','1':'Entire interval inside','2':'Entire interval outside',
                         '3':'Uncertainty intersects a pressure limit','4':'Only oxygen pressure interval'},
    })


def nominal_oxygen_comparison(capture,options,reference=None):
    checked = pressure.measurement(capture,options,reference)
    common = checked.valid&checked.partial_valid
    specified = float_value(options.get('diagnostic_nominal_mole_fraction',.21),'Nominal oxygen fraction for comparison',.005,1.)
    difference = checked.absolute_kpa-checked.oxygen_kpa/specified
    measured = checked.absolute_kpa
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    limit = float_value(options.get('nominal_fraction_pressure_margin_kpa',2.),'Notable difference from nominal oxygen fraction',.05,50.)
    flags = checked.flags.copy()
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    valid = common&area
    large = valid&(np.abs(difference)>limit)
    original = checked.at(x,y)
    return checked,measured,difference,flags,{'diagnostic_nominal_oxygen_fraction':specified,'does_not_adopt_assumed_total_pressure':True,
          'pixels_where_actual_oxygen_correction_changes_total':int(large.sum()),'significant_pressure_correction_kpa':limit,
          'oxygen_bias_maximum_kpa':float(np.max(np.abs(difference[valid]))) if valid.any() else None,
          'same_original_point':original|{'diagnostic_fixed_mixture_total_kpa':float(checked.oxygen_kpa[y,x]/specified) if checked.partial_valid[y,x] else None}}


def _weighted_median(values,mask,threshold):
    chosen = values[mask]
    return float(np.median(chosen)) if len(chosen)>=threshold else None


def classify_regions(capture, options, reference=None):
    sample = pressure.measurement(capture,options,reference)
    cells = options.get('sealed_regions')
    if not isinstance(cells,list) or not 1<=len(cells)<=20:
        raise InputError('Declare one to twenty actual native regions of separately enclosed teaching cells.')
    count_limit = int_value(options.get('minimum_chamber_observations',14),'Minimum pixels per named sealed cell',3,3000)
    touched = np.zeros(capture.shape,dtype=bool)
    status = np.zeros(capture.shape,dtype=np.uint16)
    out = []
    for index,declared in enumerate(cells,1):
        cell = Box.parse(declared,capture.shape)
        region = cell.mask(capture.shape)
        if (touched&region).any():
            raise InputError('Two physical sealed-chamber regions cannot include the same native pixels.')
        touched |= region
        good = sample.valid&region
        partial = sample.partial_valid&region
        median = _weighted_median(sample.absolute_kpa,good,count_limit)
        peak = _weighted_median(sample.oxygen_kpa,partial,count_limit)
        status[good] = 1 if median is not None else 2
        status[region&~good&partial] = 3
        observed_fraction = _weighted_median(sample.oxygen_fraction,sample.environment.oxygen.valid&region,count_limit)
        out.append({'chamber_index':index,'actual_region_ltrb':cell.as_list(),'properly_observed_total_cells':int(good.sum()),
                    'observed_partial_only_cells':int(np.count_nonzero(partial&~good)),'median_absolute_kpa':median,
                    'median_oxygen_partial_kpa':peak,'separately_measured_oxygen_fraction':observed_fraction,
                    'uncertain_optical_field_boundaries':bool(peak is not None and median is None)})
    return status,sample,{'actual_sealed_cell_count':len(out),'absolute_pressure_qualified_cells':sum(row['median_absolute_kpa'] is not None for row in out),
            'actual_chamber_region_reports':out,'original_pressures_never_shared_across_sealed_cells':True,
            'cell_region_codes':{'0':'Not evaluated','1':'Absolute pressure supported','2':'Not enough reported pressure pixels','3':'Optical only'}}
