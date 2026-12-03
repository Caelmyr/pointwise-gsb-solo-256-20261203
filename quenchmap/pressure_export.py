"""Read and transfer a calibrated physical pressure table from a retained finding."""

from dataclasses import dataclass
from io import StringIO
import csv

import numpy as np

from .geometry import Box, PixelLine
from .native import InputError, compact_json, digest, int_value, zip_bytes


UNIT_IDS = frozenset(('absolute-pressure','oxygen-pressure','first-pressure','other-pressure','oxygen-partial',
                      'lifetime-pressure','dual-colour-pressure','combined-pressure','repeat-pressure-difference'))


def _pressure_layer(analysis,source,requested):
    if requested not in UNIT_IDS:
        raise InputError('Choose a supported native optical pressure layer for the physical export.')
    if requested=='other-pressure' and (len(analysis.input_hashes)<2 or source.input_hash!=analysis.input_hashes[1]):
        raise InputError('Metric coordinates for the independent pressure layer need the actual second original grid.')
    if requested!='other-pressure' and source.input_hash!=analysis.input_hashes[0]:
        raise InputError('Pressure-sheet coordinates must refer to the primary original photographed field.')
    layer = analysis.layer(requested)
    if layer.unit!='kPa' or layer.values.shape!=source.shape:
        raise InputError('The retained result and original camera have a different physical pressure grid.')
    return layer


@dataclass(frozen=True)
class PhysicalPoint:
    x: int
    y: int
    pitch: float
    value: float | None
    flags: int
    observed: tuple

    def public(self):
        return {'native_column_row':[self.x,self.y],'film_position_mm':[self.x*self.pitch,self.y*self.pitch],
                'physical_pressure_kpa':self.value,'original_unavailable_mask':self.flags,'original_support_reasons':list(self.observed)}


def point_query(analysis,source,requested,x,y):
    layer = _pressure_layer(analysis,source,requested)
    receipt = layer.point(x,y)
    pitch = source.sensor['pixel_pitch_mm']
    record = PhysicalPoint(x,y,pitch,receipt['value'],receipt['flags'],tuple(receipt['reasons']))
    return record.public()|{'actual_source_archive_sha256':source.input_hash,'frozen_pressure_layer':requested,
                            'physical_axes':'x right / y down from the native pixel center','pressure_kind':_basis(requested)}


def _basis(identity):
    if identity in ('oxygen-pressure','oxygen-partial'):
        return 'Oxygen partial pressure'
    if identity=='repeat-pressure-difference':
        return 'Independent return pressure change'
    return 'Absolute chamber pressure'


def profile(analysis,source,selected,start,end):
    step = source.sensor['pixel_pitch_mm']
    measure = _pressure_layer(analysis,source,selected)
    wanted = PixelLine.from_options(start,end,measure.values.shape)
    points = []
    last = None
    minimum = None
    maximum = None
    for (col,row),distance in zip(wanted.cells(),wanted.distances(step)):
        data = measure.point(col,row)
        cell = PhysicalPoint(col,row,step,data['value'],data['flags'],tuple(data['reasons']))
        rise = data['value']-last if last is not None and data['value'] is not None else None
        if rise is not None:
            minimum = rise if minimum is None else min(minimum,rise)
            maximum = rise if maximum is None else max(maximum,rise)
        points.append(cell.public()|{'physical_path_station_mm':float(distance),'direct_neighbour_step_kpa':rise})
        last = data['value']
    return {'physical_length_mm':wanted.length_mm(step),'original_pressure_layer':selected,'true_grid_pitch_mm':step,
            'first_and_final_native_pixels':[list(wanted.start),list(wanted.end)],'actual_image_domain_profile':points,
            'maximum_supported_neighbour_rise_kpa':maximum,'minimum_supported_neighbour_rise_kpa':minimum,
            'independently_supported_transect_pixels':sum(row['physical_pressure_kpa'] is not None for row in points)}


def _full_table(layer,source,window,step):
    stream = StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(('native_column','native_row','film_x_mm','film_y_mm','pressure_kpa','observed','native_skip_reasons','source_sha256'))
    pitch = source.sensor['pixel_pitch_mm']
    n = 0
    good = 0
    hashes = source.input_hash
    for row in range(window.top,window.bottom,step):
        for col in range(window.left,window.right,step):
            result = layer.point(col,row)
            valid = result['value'] is not None
            writer.writerow((col,row,format(col*pitch,'.7f'),format(row*pitch,'.7f'),
                  format(result['value'],'.8f') if valid else '',int(valid),' / '.join(result['reasons']),hashes))
            n += 1
            good += valid
    return stream.getvalue().encode('utf-8'),n,good


def sheet(analysis,source,requested,region=None,step=1):
    layer = _pressure_layer(analysis,source,requested)
    box = Box.parse(region,source.shape)
    grid = int_value(step,'Report native pixel step',1,24)
    if box.pixel_count/(grid**2)>85000:
        raise InputError('Choose a smaller area or a larger measured pixel step for the physical export.')
    daily,n,count = _full_table(layer,source,box,grid)
    headers = {'version':'quenchmap-pressure-evidence-grid/1','selected_source_sha256':source.input_hash,
               'source_is_original_nominal_channel':requested!='other-pressure','paired_sources_if_any':list(analysis.input_hashes),
               'frozen_finding_engine':analysis.version,'original_plane_size':list(source.shape),'numeric_layer':requested,
               'physical_pressure_convention':_basis(requested),'original_plot_unit':'kPa','native_film_pitch_mm':source.sensor['pixel_pitch_mm'],
               'reported_native_detector_window':box.as_list(),'reported_grid_step_px':grid,'output_locations':n,
               'independently_observed_numeric_locations':count,'retained_numeric_csv_sha256':digest(daily),
               'fit_settings':analysis.options,'unknown_pixels_are_present_as_blank_readings':True}
    return zip_bytes({'pressure-grid.csv':daily,'physical-geometry.json':compact_json(headers)})


def gauge_table(source, state=None):
    if state is not None:
        source.state(state)
    pitch = source.sensor['pixel_pitch_mm']
    retained = [one for one in source.taps if state is None or one.state==state]
    stream = StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(('source_capture_sha256','source_clock_id','gauge_id','optical_state','reference_role',
                     'original_column','original_row','film_x_mm','film_y_mm','source_tap_time_s',
                     'camera_state_time_s','relative_clock_offset_s','independent_absolute_kpa','gauge_read_sd_kpa'))
    for item in retained:
        _,scene = source.state(item.state)
        col,row = item.pixel
        writer.writerow((source.input_hash,source.info['reference_clock'],item.name,item.state,item.role,col,row,col*pitch,row*pitch,
                         item.time_s,scene.time_s,item.time_s-scene.time_s,item.pressure_kpa,item.sd_kpa))
    return stream.getvalue().encode('utf-8')
