"""Compare optical gas pressures with synchronized original physical taps at native stations."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from . import environment, pressure
from .geometry import Box, PixelLine
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Tally:
    local_coverage: np.ndarray
    pressure_error: np.ndarray
    closest_measured_gauge: np.ndarray
    audit_quality: np.ndarray
    flags: np.ndarray
    report: dict


def _local_cells(shape,x,y,radius):
    row,col = np.indices(shape)
    distance = np.hypot(row-y,col-x)
    return distance,distance<=radius


def compare_taps(capture,options,other=None):
    optical = pressure.measurement(capture,options,other)
    current = optical.environment.state
    selected = environment.physical_taps(capture,states=(current.key,))
    if not selected:
        raise InputError('Select a physical state with an independently recorded pressure gauge.')
    radius = int_value(options.get('gauge_audit_radius_px',5),'Native gauge aperture radius',1,24)
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    alignment = float_value(options.get('maximum_gauge_sync_gap_s',.034),'Independent gauge maximum time offset',1e-7,10.)
    n_min = int_value(options.get('minimum_gauge_audit_pixels',8),'Minimum independent original pressure samples',3,250)
    threshold = float_value(options.get('tap_comparison_limit_kpa',2.),'Allowed local gauged pressure residual',.02,30.)
    factor = float_value(options.get('tap_comparison_uncertainty',2.25),'Independent uncertainty allowance multiplier',.5,8.)
    t = np.zeros(capture.shape,dtype=np.uint16)
    e = np.full(capture.shape,np.nan)
    distance = np.full(capture.shape,np.inf)
    status = np.zeros(capture.shape,dtype=np.uint16)
    receipts = []
    failures = 0
    for gauge in selected:
        x,y = gauge.pixel
        synchronized = environment.timestamp_link(capture,gauge,alignment)
        delta,near = _local_cells(capture.shape,x,y,radius)
        substantiated = area&near&optical.valid&synchronized
        n = int(np.count_nonzero(substantiated))
        local_mean = float(np.median(optical.absolute_kpa[substantiated])) if n>=n_min else None
        error = local_mean-gauge.pressure_kpa if local_mean is not None else None
        allowed = float(np.hypot(gauge.sd_kpa,np.median(optical.total_sd[substantiated])/max(1,np.sqrt(n*.5)))) if n>=n_min else None
        qualified = error is not None and abs(error)<=max(threshold,factor*allowed)
        check = 1 if qualified else 2 if error is not None else 3
        failures += check==2
        t += near&area
        replace = area&near&(delta<distance)
        distance = np.where(replace,delta,distance)
        e[replace] = error if error is not None else np.nan
        status[replace] = check
        receipts.append(gauge.public()|{'true_clock_compatibility':synchronized,'gauge_footprint_supported_pixels':n,
            'observed_optical_median_kpa':local_mean,'optical_minus_gauge_kpa':error,'conditional_error_sigma_kpa':allowed,
            'physical_comparison':'confirmed' if check==1 else 'measured disagreement' if check==2 else 'missing independent evidence'})
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    mark(flags,t==0,Reason.PARTNER_MISSING)
    mark(flags,status==3,Reason.CALIBRATION_LIMIT)
    return Tally(t,e,distance,status,flags,{'photographed_sample_state':current.public(),
              'independent_pressure_gauge_aperture_radius_px':radius,'local_optical_pressure_sigma_multiplier':factor,
              'minimum_actual_local_support_count':n_min,'optical_gauge_failure_count':failures,
              'gauge_records':receipts,'declared_gauge_uncertainty_not_source_lifetime':True,
              'gauge_status_keys':{'0':'No original tap follows this point','1':'Agreement','2':'Disagreement','3':'Not witnessed'}})


def line_measure(capture,options,reference=None):
    measured = pressure.measurement(capture,options,reference)
    path = PixelLine.from_options(options.get('line_start'),options.get('line_end'),capture.shape)
    scale = capture.sensor['pixel_pitch_mm']
    points_read = []
    previous = None
    jumps = 0
    threshold = float_value(options.get('observed_gradient_threshold_kpa',4.),'Minimum separately observed pressure step',.02,30.)
    largest = None
    for (x,y),physical in zip(path.cells(),path.distances(scale)):
        observed = measured.at(x,y)
        now = observed['reported_absolute_kpa']
        delta = now-previous if now is not None and previous is not None else None
        if delta is not None:
            magnitude = abs(delta)
            largest = magnitude if largest is None else max(largest,magnitude)
            jumps += magnitude>=threshold
        points_read.append(observed|{'axis_distance_mm':float(physical),'adjacent_supported_pressure_step_kpa':delta})
        previous = now
    return measured,{'physical_start_column_row':list(path.start),'physical_end_column_row':list(path.end),
           'chamber_film_line_length_mm':path.length_mm(scale),'original_step_limit_kpa':threshold,
           'largest_direct_neighbour_pressure_change_kpa':largest,'actual_absolute_pressure_steps':jumps,
           'missing_absolute_pressure_stations':sum(row['reported_absolute_kpa'] is None for row in points_read),
           'original_pressure_transect':points_read}


def adjacent_pressure_zones(capture,options,reference=None):
    optical = pressure.measurement(capture,options,reference)
    low = float_value(options.get('pressure_lower_cut_kpa',45.),'First physical pressure boundary',.01,230.)
    high = float_value(options.get('pressure_upper_cut_kpa',70.),'Second physical pressure boundary',low+.04,250.)
    near = float_value(options.get('zone_pressure_guard_sigma',1.),'Pressure band confidence guard',0.,5.)
    minimum = int_value(options.get('minimum_zone_native_cells',8),'Minimum connected actually measured cells',2,1000)
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    valid = optical.valid&area
    med = optical.absolute_kpa
    bound = optical.total_sd*near
    a = valid&(med+bound<low)
    b = valid&(med-bound>low)&(med+bound<high)
    c = valid&(med-bound>high)
    native_codes = np.select((a,b,c),(1,2,3),default=0)
    result = np.zeros(capture.shape,dtype=np.uint16)
    records = []
    for mask,role in ((a,1),(b,2),(c,3)):
        tags,n = label(mask)
        counts = np.bincount(tags.ravel())
        original_ids = np.flatnonzero(np.arange(n+1)>0)
        credible = original_ids[counts[original_ids]>=minimum]
        for component in credible[:85]:
            connected = tags==component
            result[connected]=role
            ys,xs = np.where(connected)
            records.append({'pressure_band_class':role,'by_region_original_pixels':int(counts[component]),
                 'mean_optical_pressure_kpa':float(np.mean(med[connected])),'physical_coverage_sq_mm':float(counts[component])*capture.sensor['pixel_pitch_mm']**2,
                 'incident_native_bounds_ltrb':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]})
    ambiguous = valid&(native_codes==0)
    result[ambiguous] = 4
    flags = optical.flags.copy()
    mark(flags,~area,Reason.OUTSIDE_REGION)
    return result,optical,flags,{'original_pressure_zone_count':len(records),'physical_cut_levels_kpa':[low,high],
                    'measured_threshold_uncertain_pixels':int(ambiguous.sum()),'minimum_component_size':minimum,
                    'pressure_field_components':[row for row in records],
                    'zone_codes':{'0':'No supported region','1':'Below lower cut','2':'Between cuts','3':'Above upper cut','4':'Uncertain'}}
