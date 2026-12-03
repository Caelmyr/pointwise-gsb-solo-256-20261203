"""Native pressure gradients and physical regional summaries without filling missing areas."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from . import pressure
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Gradient:
    x: np.ndarray
    y: np.ndarray
    magnitude: np.ndarray
    sigma: np.ndarray
    flags: np.ndarray
    combined: np.ndarray
    report: dict


def _baseline(original,uncertainty,valid,length,spacing):
    height,width = original.shape
    selected = np.s_[length:height-length,length:width-length]
    x = np.zeros_like(original)
    y = np.zeros_like(original)
    rows_away = np.s_[2*length:height,length:width-length]
    rows_close = np.s_[:height-2*length,length:width-length]
    cols_away = np.s_[length:height-length,2*length:width]
    cols_close = np.s_[length:height-length,:width-2*length]
    x[selected] = (original[cols_away]-original[cols_close])/(2*length*spacing)
    y[selected] = (original[rows_away]-original[rows_close])/(2*length*spacing)
    xs = np.zeros_like(original)
    ys = np.zeros_like(original)
    xs[selected] = np.hypot(uncertainty[cols_away],uncertainty[cols_close])/(2*length*spacing)
    ys[selected] = np.hypot(uncertainty[rows_away],uncertainty[rows_close])/(2*length*spacing)
    measure = valid.copy()
    measure[:length] = measure[-length:] = False
    measure[:, :length] = measure[:,-length:] = False
    for ix in range(2*length+1):
        measure[selected] &= valid[length:height-length,ix:width-2*length+ix] & valid[ix:height-2*length+ix,length:width-length]
    return x,y,xs,ys,measure


def gradient(capture,options,reference=None):
    fitted = pressure.measurement(capture,options,reference)
    domain = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    length = int_value(options.get('gradient_physical_baseline_px',2),'Physical derivative baseline in native pixels',1,14)
    if 2*length>=min(capture.shape):
        raise InputError('The original pressure image is too small for this physical derivative baseline.')
    pressure_axis = options.get('gradient_channel','total')
    if pressure_axis not in ('total','oxygen'):
        raise InputError('Choose total or oxygen pressure for the actual physical gradient.')
    mode = pressure_axis=='total'
    measured = fitted.absolute_kpa if mode else fitted.oxygen_kpa
    sigmas = fitted.total_sd if mode else fitted.oxygen_sd
    valid = (fitted.valid if mode else fitted.partial_valid)&domain
    pitch = capture.sensor['pixel_pitch_mm']
    px,py,sx,sy,condition = _baseline(measured,sigmas,valid,length,pitch)
    strength = np.hypot(px,py)
    sigma_mag = np.hypot(sx,sy)
    limit = float_value(options.get('pressure_step_gradient_limit_kpa_mm',2.),'Pressure gradient attention threshold',.005,80.)
    actual = condition & (strength>np.maximum(limit,2.5*sigma_mag))
    focus = np.select((condition&~actual,actual),(1,2),default=0)
    _, regions = label(actual)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~domain,Reason.OUTSIDE_REGION)
    mark(flags,domain&~condition,Reason.PARTNER_MISSING)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    return Gradient(px,py,strength,sigma_mag,flags,focus,{
        'physical_gradient_channel':pressure_axis,'native_derivative_link_mm':2*pitch*length,
        'paired_gradient_cells':int(condition.sum()),'strong_original_pressure_gradient_cells':int(actual.sum()),
        'measured_connected_pressure_gradient_regions':regions,'gradient_guard_kpa_mm':limit,
        'native_station':fitted.at(x,y)|{'valid_physical_original_gradient':bool(condition[y,x]),
                        'pressure_gradient_kpa_mm':float(strength[y,x]) if condition[y,x] else None},
        'computed_neighbour_links_never_cross_missing_pressure_support':True,
    })


def _read_area(raw,shape):
    if not isinstance(raw,list) or not 2<=len(raw)<=24:
        raise InputError('Supply two to twenty-four observed native rectangles for chamber pressure comparison.')
    entries = tuple(Box.parse(item,shape) for item in raw)
    overlap = np.zeros(shape,dtype=bool)
    for box in entries:
        mask = box.mask(shape)
        if (mask&overlap).any():
            raise InputError('Declared different physical pressure patches cannot count one native site twice.')
        overlap |= mask
    return entries


def compare_regions(capture,options,reference=None):
    fitted = pressure.measurement(capture,options,reference)
    width,height = capture.shape[1],capture.shape[0]
    supplied = options.get('pressure_boxes',[[0,0,width//2,height],[width//2,0,width,height]])
    region = _read_area(supplied,capture.shape)
    n_min = int_value(options.get('minimum_region_native_pixels',16),'Independently read pressure sites per region',3,4000)
    confidence = float_value(options.get('regional_pressure_comparison_sigma',2.),'Conservative local median comparison factor',.5,6.)
    range_threshold = float_value(options.get('same_pressure_regions_tolerance_kpa',1.6),'Optical regional contrast tolerance',.02,35.)
    phase_area = np.zeros(capture.shape,dtype=np.uint16)
    summaries = []
    for index,box in enumerate(region,1):
        crop = box.mask(capture.shape)
        mask = crop&fitted.valid
        count = int(mask.sum())
        pressure_here = fitted.absolute_kpa[mask]
        physical = float(np.median(pressure_here)) if count>=n_min else None
        robust = float(np.median(np.abs(pressure_here-physical))*1.4826) if physical is not None else None
        ratio = float(count/box.pixel_count)
        uncertainty_on_central = float(np.hypot(np.median(fitted.total_sd[mask]),robust/max(1.,np.sqrt(count*.55)))) if robust is not None else None
        phase_area[mask] = index
        full = {'region_id':index,'native_rectangle_ltrb':box.as_list(),'original_plate_area_sq_mm':box.pixel_count*capture.sensor['pixel_pitch_mm']**2,
                'actual_supported_pixels':count,'joint_absolute_fraction':ratio,'absolute_pressure_median_kpa':physical,
                'optical_pressure_robust_spread_kpa':robust,'conditional_pressure_center_error_kpa':uncertainty_on_central}
        summaries.append(full)
    comparisons = []
    for i,first in enumerate(summaries):
        for second in summaries[i+1:]:
            a,b = (part['absolute_pressure_median_kpa'] for part in (first,second))
            if a is None or b is None:
                comparisons.append({'pair':[first['region_id'],second['region_id']],'actual_pressure_difference_kpa':None,'comparison':'insufficient original pixels'})
                continue
            ra,rb = (part['conditional_pressure_center_error_kpa'] for part in (first,second))
            margin = max(range_threshold,confidence*np.hypot(ra,rb))
            displacement = float(b-a)
            comparisons.append({'pair':[first['region_id'],second['region_id']],'actual_pressure_difference_kpa':displacement,
                          'physical_difference_tolerance_kpa':float(margin),'comparison':'physically different' if abs(displacement)>margin else 'within joint tolerance'})
    return phase_area,fitted,{'pressure_region_summary':summaries,'actual_native_pressure_region_pairs':comparisons,
                'physically_distinct_region_pairs':sum(one['comparison']=='physically different' for one in comparisons),
                'numbers_from_actual_complete_native_pressure_masks':True}
