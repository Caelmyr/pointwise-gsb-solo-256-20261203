"""Browser adapters for native pressure, exposure, and independent reference diagnostics."""

from types import MappingProxyType

import numpy as np

from . import (channel_fusion, composition, detector_metrology, edge_mixture, forward_response, gate_quality, gauge_check, pressure, pressure_errors,
               reference_domains, reference_models, repeat, sensor_receipts, spatial_stats, stability,
               thermal_audit, time_comparison)
from .layers import Reason, mark
from .native import InputError


def build(raster,metric,zone):
    def output(layers,report,key,title,unit='px'):
        return tuple(layers),report|{'primary_metric':metric(title,report[key],unit)}

    def schedule(capture,options,other):
        measured = gate_quality.timing(capture,options)
        layers = (
            raster('shutter-coverage','Actual share of original optical delay span','fraction',measured.coverage,measured.flags,'magnitude',(0,1)),
            raster('supported-native-gates','Actual original usable gates','gates',measured.count,measured.flags,'magnitude'),
            raster('unobserved-native-gates','Gates with independent evidence absent','gates',measured.missing,measured.flags),
            raster('clipped-native-gates','Measured original clipped codes','gates',measured.saturated,measured.flags),
            raster('independently-timed-gap','Longest unsupported interval','µs',measured.longest_gap,measured.flags),
            raster('observed-delay','Union of physically recorded shutters','µs',measured.duration,measured.flags),
            raster('overlapping-shutters','Overlap of actually observed delay windows','µs',measured.overlaps,measured.flags),
            raster('gate-depth-authority','True gate timing coverage verdict','class',measured.strict_windows,measured.flags,'zones',(0,1)),
        )
        return output(layers,measured.receipt,'observed_qualification_pixels','Pixels with independently supported gate intervals')

    def unused_gate(capture,options,other):
        result = gate_quality.held_gate(capture,options)
        layers = (
            raster('unused-photon-count','Independently held corrected native gate','ADU',result.actual,result.flags,'gray'),
            raster('model-photon-count','Prediction on real withheld gate bounds','ADU',result.predicted,result.flags),
            raster('separate-optical-residual','Independent gate physical discrepancy','ADU',result.signed_error,result.flags,'diverging'),
            raster('held-observation-z-score','Independent gate variation','sigma',result.normalized_error,result.flags,'diverging'),
            raster('rate-withheld-gate','Change on leaving one true gate out','1/µs',result.rate_changes,result.flags,'diverging'),
        )
        return output(layers,result.receipt,'independent_corrected_gate_checked_pixels','Native cells with an independent original gate check')

    def pressure_gauge(capture,options,other):
        local = gauge_check.compare_taps(capture,options,other)
        _,area = zone(capture,options)
        views = (
            raster('chamber-physical-gauge-status','Independent original gauge verdict','class',local.audit_quality,area,'zones',(0,3)),
            raster('pressure-gauge-residual','Optical to actual local gauge difference','kPa',local.pressure_error,local.flags,'diverging'),
            raster('closest-original-gauge','Distance to held pressure tap','px',local.closest_measured_gauge,local.flags),
            raster('nominal-tap-cover','Actual gauge neighborhood membership count','gauges',local.local_coverage,area,'magnitude'),
        )
        return output(views,local.report,'optical_gauge_failure_count','Native tap regions with measured disagreement','gauges')

    def transect(capture,options,other):
        measured,summary = gauge_check.line_measure(capture,options,other)
        _,area = zone(capture,options)
        return output((raster('absolute-pressure','Actual optical chamber pressure','kPa',measured.absolute_kpa,measured.flags|area),),
                      summary,'largest_direct_neighbour_pressure_change_kpa','Largest measured adjacent pressure step','kPa')

    def pressure_zones(capture,options,other):
        codes,optical,flags,report = gauge_check.adjacent_pressure_zones(capture,options,other)
        return output((raster('measured-pressure-bands','Physically supported connected pressure classes','class',codes,flags,'zones',(0,4)),
                       raster('absolute-pressure','Original qualified chamber pressure','kPa',optical.absolute_kpa,flags)),
                       report,'original_pressure_zone_count','Measured contiguous pressure regions','regions')

    def certified_domain(capture,options,other):
        outcome = reference_domains.review(capture,options,other)
        _,area = zone(capture,options)
        layers = (raster('reference-domain-decision','Original pressure and temperature calibration domain','class',outcome.statuses,area,'zones',(0,3)),
            raster('original-hull-distance','Signed distance from actual gauged domain','normalized',outcome.geometric_distance,outcome.flags,'diverging'),
            raster('confidence-hull-distance','Worst independent temperature-pressure uncertainty','normalized',outcome.rigorous_distance,outcome.flags,'diverging'),
            raster('oxygen-pressure','Actual oxygen pressure at fitted sites','kPa',outcome.estimate.oxygen_kpa,outcome.flags))
        return output(layers,outcome.receipt,'entire_uncertainty_interval_inside_hull_pixels','Pressure cells fully supported by gauge domain')

    def calibrated_density(capture,options,other):
        distance,count,support,flags,summary = reference_domains.reference_density(capture,options,other)
        layers = (raster('closest-actual-gauge','Nearest independently gauged condition','normalized',distance,flags),
                  raster('actual-calibration-density','Actual neighboring reference states','states',count,flags,'magnitude'),
                  raster('calibration-density-receipt','Local pressure-standard availability','class',support,flags,'zones',(0,1)))
        return output(layers,summary,'locally_supported_pressure_pixels','Pixels with physically nearby gauged references')

    def standard_jackknife(capture,options,other):
        source = other or capture
        summary = reference_domains.leave_one_standard(source,options)
        example = pressure.measurement(capture,options,other)
        _,area = zone(capture,options)
        layer = raster('oxygen-pressure','Pressure calculated with the original witness set','kPa',example.oxygen_kpa,example.partial_flags|area)
        return output((layer,),summary,'withholding_retains_precision_for_taps','Measured pressure standards with stable independent prediction','taps')

    def ratio_interval(capture,options,other):
        result = composition.guaranteed_interval(capture,options,other)
        _,area = zone(capture,options)
        flags = result.flags
        layers = (raster('physical-pressure-limit','Pressure interval compliance','class',result.comparison_class,area,'zones',(0,4)),
                  raster('absolute-lower','Lower absolute-pressure bound','kPa',result.lower,flags),
                  raster('absolute-upper','Upper absolute-pressure bound','kPa',result.upper,flags),
                  raster('absolute-range-width','Absolute pressure interval width','kPa',result.upper-result.lower,flags))
        return output(layers,result.report,'checked_intervals_inside_limits','Native cells whose full pressure interval qualifies')

    def nominal_mix(capture,options,other):
        evidence,actual,comparison,flags,summary = composition.nominal_oxygen_comparison(capture,options,other)
        layers = (raster('actual-oxygen-normalization','Measured mixture total minus fixed-mixture result','kPa',comparison,flags,'diverging'),
                  raster('absolute-pressure','Actual thermodynamic pressure with measured gas mixture','kPa',actual,flags),
                  raster('oxygen-pressure','Actual oxygen partial pressure','kPa',evidence.oxygen_kpa,evidence.partial_flags))
        return output(layers,summary,'pixels_where_actual_oxygen_correction_changes_total','Original pressure pixels affected by gas mixture')

    def sealed_cells(capture,options,other):
        codes,piece,report = composition.classify_regions(capture,options,other)
        _,area = zone(capture,options)
        return output((raster('physical-cell-qualification','Each sealed cell reviewed separately','class',codes,area,'zones',(0,3)),
                       raster('absolute-pressure','Native sealed chamber pressure','kPa',piece.absolute_kpa,piece.flags|area)),
                       report,'absolute_pressure_qualified_cells','Areas with supported absolute pressure','cells')

    def optical_loss(capture,options,other):
        result = stability.compare_originals(capture,other,options)
        _,area = zone(capture,options)
        layers = (raster('optical-stability-class','Original optical change or pressure-change class','class',result.state,area,'zones',(0,4)),
             raster('gated-brightness-retention','Gated amplitude ratio across original acquisitions','ratio',result.gating_signal_ratio,result.flags),
             raster('red-brightness-retention','Independent pressure-sensitive colour retention','ratio',result.colour_response_ratio,result.flags),
             raster('independent-ref-retention','Independent reference-band retention','ratio',result.reference_colour_ratio,result.flags),
             raster('paired-pressure-delta','Actual independently measured pressure change','kPa',result.measured_pressure_delta,result.flags,'diverging'))
        return output(layers,result.report,'material_signal_loss_with_pressure_fixed_pixels','Original fixed-pressure film pixels with light loss')

    def dose_ledger(capture,options,other):
        summary = stability.dye_response_over_dose(capture,options,other)
        index = capture.state(summary['same_physical_pressure_gauge']['state'])[0]
        source,keep = capture.frame(index,'reference')
        _,area = zone(capture,options)
        mark(area,~keep,Reason.MISSING_FRAME)
        return output((raster('independent-dose-raw','Original reference exposure of the selected stable tap','ADU',source,area,'gray'),),
                      summary,'actual_distinct_pressure_matched_states','Physically comparable dose observations','states')

    def sensor_clocks(capture,options,other):
        out = sensor_receipts.joint_clock_support(capture,options)
        layers = (raster('independent-clock-support','Joint true temperature and gas sensor count','states',out.common,out.flags,'magnitude'),
              raster('temperature-coverage','Actual thermometer readings on the independent clock','states',out.thermal,out.flags,'magnitude'),
              raster('composition-coverage','Actual oxygen samples across all included states','states',out.oxygen,out.flags,'magnitude'),
              raster('joint-sensor-last','Time of latest actual common reading','s',out.latest,out.flags),
              raster('thermometer-oxygen-gap','Maximum real missing comparison time','s',out.gap,out.flags))
        return output(layers,out.summary,'joint_sensor_state_supported_pixels','Pixels with sufficient joint independent sensor timing')

    def environment_return(capture,options,other):
        t,x,codes,thermal,gas,summary = sensor_receipts.sensor_repeat(capture,other,options)
        _,area = zone(capture,options)
        return output((raster('sensor-independence-return','Measured chamber environment repeat status','class',codes,area,'zones',(0,4)),
                    raster('surface-temperature-revisit','True independent thermometer difference','°C',t,thermal,'diverging'),
                    raster('composition-independent-revisit','True independent oxygen mole-fraction difference','fraction',x,gas,'diverging')),
                    summary,'same_known_chamber_environment_pixels','Revisited pixels with independently common state')

    def fits(capture,options,other):
        a,b,difference,flags,report = reference_models.spatial_models(capture,options,other)
        return output((raster('linear-fit-kpa','Standard linear oxygen-quench calibration','kPa',a,flags),
                       raster('curved-fit-kpa','Alternative monotone pressure fit','kPa',b,flags),
                       raster('pressure-model-spread','Pressure difference between qualified models','kPa',difference,flags,'diverging')),
                      report,'pixels_admitted_by_both_models','Original pixels admitted by both pressure models')

    def tap_thermometer(capture,options,other):
        result = thermal_audit.check_at_gauge(capture,options,other)
        _,area = zone(capture,options)
        layers = (raster('thermal-check-status','Pressure-tap independent original thermal audit','class',result.status,area,'zones',(0,2)),
             raster('held-independent-thermometer','Original independently measured film temperature','°C',result.measured,result.flags),
             raster('optical-conditional-thermometer','Optical temperature conditioned on real pressure and mixture','°C',result.estimated,result.flags),
             raster('held-temperature-difference','Conditional optical minus independent temperature','°C',result.deviation,result.flags,'diverging'),
             raster('residual-pressure-at-tap','Residual at the actual thermometer and pressure gauge','kPa',result.pressure_equivalent,result.flags,'diverging'),
             raster('thermometer-uncertainty-conditional','Measured joint temperature uncertainty','°C',result.transport_sigma,result.flags))
        return output(layers,result.report,'purely_optical_temperature_comparison_pixels','Actual temperature comparisons anchored by pressure taps')

    def temperature_slope(capture,options,other):
        total,partial,scenario,flags,audit = thermal_audit.thermal_derivative(capture,options,other)
        return output((raster('thermal-pressure-slope','Pressure sensitivity to independent film temperature','kPa/°C',total,flags,'diverging'),
                       raster('thermal-oxygen-slope','Oxygen pressure sensitivity to film temperature','kPa/°C',partial,flags,'diverging'),
                       raster('critical-thermal-pressure-coupling','Temperature relevance in the pressure fit','class',scenario,flags,'zones',(0,1))),
                      audit,'significant_temperature_coupling_pixels','Measured pixels where temperature is significant')

    def time_profile(capture,options,other):
        profile = time_comparison.native_timeline(capture,options,other)
        _,area = zone(capture,options)
        layers = (raster('optical-pressure-state-change','Change from first to last actual film reading','kPa',profile.change,profile.flags,'diverging'),
             raster('local-pressure-rate','Largest consecutive actual pressure rate','kPa/s',profile.local_rate,profile.flags,'diverging'),
             raster('optical-gauge-peak-pressure','Optical peak pressure over original states','kPa',profile.maximum,profile.flags),
             raster('optical-gauge-peak-time','Actual clock time of peak optical pressure','s',profile.time_at_high,profile.flags),
             raster('physically-observed-timeline-count','Measured state count by detector pixel','states',profile.count,area,'magnitude'))
        return output(layers,profile.details,'timeline_admitted_pixels','Native pressure pixels with physical timeline')

    def lag_return(capture,options,other):
        first,next_,delta,code,flags,report = time_comparison.repeat_temporal(capture,other,options)
        _,area = zone(capture,options)
        return output((raster('repeat-lag-qualification','Independent film response return class','class',code,area,'zones',(0,4)),
                    raster('first-optical-lag','Initial physically fitted film response','s',first.lag_s,first.flags),
                    raster('repeat-optical-lag','Independent film response','s',next_.lag_s,next_.flags),
                    raster('difference-in-conditional-lag','Independently measured film lag change','s',delta,flags,'diverging')),
                    report,'actual_independently_confirmed_lag_change_pixels','Original locations with confirmed lag change')

    def channel_intersection(capture,options,other):
        result = channel_fusion.combine(capture,options,other)
        _,area = zone(capture,options)
        layers = (raster('joint-channel-evidence','Conditional measured optical agreement','class',result.codes,area,'zones',(0,4)),
             raster('combined-pressure','Pressure from compatible independently measured optical channels','kPa',result.pressure,result.flags),
             raster('physical-pressure-uncertainty','Combined pressure uncertainty with shared sensors','kPa',result.pressure_sd,result.flags),
             raster('independent-colour-weight','Allowed contribution of each observed band','ratio',result.colour_weight,result.flags,'magnitude',(0,1)),
             raster('sensor-shared-uncertainty','Common film thermometer and oxygen uncertainty','kPa',result.common_sensor_sd,result.flags))
        return output(layers,result.report,'paired_independent_optical_channel_agreement_pixels','Original pixels confirming compatible optical pressure')

    def discordant_channels(capture,options,other):
        value,common,gate,colour,flags,report = channel_fusion.discordance_sources(capture,options,other)
        return output((raster('nonshared-optical-residual','Separate optical pressure difference minus common terms','sigma',value,flags,'diverging'),
                   raster('temperature-composition-uncertainty','Common independently observed terms','kPa',common,flags),
                   raster('gated-physical-environment-sigma','Lifetime environment and calibration contribution','kPa',gate,flags),
                   raster('colour-physical-environment-sigma','Colour environment and calibration contribution','kPa',colour,flags)),
                   report,'raw_channel_comparison_pressure_difference_definite','Original pressure discrepancies beyond common sensor noise')

    def native_gradient(capture,options,other):
        detected = spatial_stats.gradient(capture,options,other)
        layers = (raster('physical-step-class','Measured pressure gradient authority','code',detected.combined,detected.flags,'zones',(0,2)),
                  raster('native-pressure-gradient','Original fitted pressure gradient magnitude','kPa/mm',detected.magnitude,detected.flags),
                  raster('pressure-gradient-x','Actual signed pressure change along columns','kPa/mm',detected.x,detected.flags,'diverging'),
                  raster('pressure-gradient-y','Actual signed pressure change along rows','kPa/mm',detected.y,detected.flags,'diverging'),
                  raster('pressure-gradient-uncertainty','Original gradient conditional uncertainty','kPa/mm',detected.sigma,detected.flags))
        return output(layers,detected.report,'strong_original_pressure_gradient_cells','Native measured pressure edges')

    def regional_pressure(capture,options,other):
        bands,physical,report = spatial_stats.compare_regions(capture,options,other)
        _,area = zone(capture,options)
        return output((raster('native-pressure-comparison-regions','Actual independently covered pressure regions','class',bands,area,'zones'),
                       raster('absolute-pressure','Complete qualifying optical pressure map','kPa',physical.absolute_kpa,physical.flags|area)),
                      report,'physically_distinct_region_pairs','Region pairs with independent pressure separation','pairs')

    def camera_reference(capture,options,other):
        measured = detector_metrology.compare_reference(capture,options)
        _,area = zone(capture,options)
        layers = (raster('held-camera-original','Actual independent reserved camera original','ADU',measured.measured,measured.flags,'gray'),
             raster('predicted-camera-original','Response from other reference originals','ADU',measured.expected,measured.flags),
             raster('camera-held-residual','Corrected independent reference deviation','ADU',measured.residual,measured.flags,'diverging'),
             raster('camera-reference-source-status','Photographic independent camera reference decision','class',measured.status,area,'zones',(0,2)))
        return output(layers,measured.report,'real_supported_camera_reference_cells','Independent original camera reference pixels')

    def adc_limit(capture,options,other):
        observed,ceiling,floor,width,flags,report = detector_metrology.detector_censoring(capture,options)
        return output((raster('clipped-code-inventory','Originally observed clipped detector codes','frames',ceiling,flags,'magnitude'),
              raster('zero-code-inventory','Actually measured zero detector codes','frames',floor,flags,'magnitude'),
              raster('native-measured-code-inventory','Independent detector code support','frames',observed,flags,'magnitude'),
              raster('supported-adc-span','Actual uncensored camera count span','ADU',width,flags)),
              report,'real_covered_and_clipped_codes','True native detector clips','codes')

    def separate_causes(capture,options,other):
        pressure_contribution,gas,closed,outcome,flags,report = repeat.decomposition_by_sensor(capture,other,options)
        _,area = zone(capture,options)
        return output((raster('pressure-change-sources','Absolute and oxygen fraction changes, separated','class',outcome,area,'zones',(0,4)),
             raster('partial-from-total-pressure','Oxygen pressure change associated with absolute pressure','kPa',pressure_contribution,flags,'diverging'),
             raster('partial-from-gas-mix','Oxygen pressure change associated with composition','kPa',gas,flags,'diverging'),
             raster('oxygen-change-closure','Total observed oxygen partial pressure change','kPa',closed,flags,'diverging')),
             report,'cancelling_true_pressure_and_fraction_changes','Pixels with opposed actual pressure and mixture changes')

    def boundary(capture,options,other):
        result = edge_mixture.measure(capture,options,other)
        _,area = zone(capture,options)
        fitting = area.copy()
        hold = area.copy()
        mark(fitting,~result.fitting_mask,Reason.UNRESOLVED_GEOMETRY)
        mark(hold,~result.compare_mask,Reason.PARTNER_MISSING)
        return output((raster('measured-chamber-mix','Pressure-boundary first component optical share','ratio',result.first_share,fitting,'magnitude',(0,1)),
                raster('actual-gate-fit-gain','Original two-pressure optical evidence improvement','weighted square',result.improvement,fitting),
                raster('real-boundary-return-error','Actual independent mixture gate residual','ADU',result.held_residual,hold,'diverging'),
                raster('single-pressure-return-error','Actual independent one-rate gate residual','ADU',result.no_mix_held_residual,hold,'diverging')),
                result.stats,'admitted_mixture_map_pixels','Optically mixed pressure boundary pixels')

    def forward_gate(capture,options,other):
        result = forward_response.verify(capture,options,other)
        _,area = zone(capture,options)
        layers = (
            raster('gauged-held-pressure-mode','Independently supported pressure-to-photon prediction','class',result.across_region,area,'zones',(0,3)),
            raster('observed-forward-gate','Independently held native optical signal','ADU',result.counts,result.flags,'gray'),
            raster('predicted-from-pressure-gauge','Optical counts predicted from independent pressure','ADU',result.proposal,result.flags),
            raster('forward-physical-pressure-error','Pressure-based prediction versus held gate','ADU',result.change,result.flags,'diverging'),
            raster('forecast-original-uncertainty','Independently propagated optical prediction uncertainty','ADU',result.sigma,result.flags),
            raster('pressure-driven-quench-rate','Expected quenching rate from actual gas pressure','1/µs',result.rate,result.flags),
        )
        return output(layers,result.receipt,'optical_pressure_prediction_agrees_in_held_gate_pixels','Independent gate sites confirming the gauged pressure')

    def forward_joint(capture,options,other):
        physical,residual,joint,flags,receipt = forward_response.compatibility_by_quench(capture,options,other)
        views = (
            raster('optical-absolute-pressure-residual','Measured absolute pressure minus gauge','kPa',physical,flags,'diverging'),
            raster('gauged-optical-held-error','Pressure gauge forward error on withheld optical gate','sigma',residual,flags,'diverging'),
            raster('paired-physical-sigma-tests','Joint optical pressure and photon-count discrepancy','sigma',joint,flags),
        )
        return output(views,receipt,'physically_conditioned_joint_pressure_and_gate_checks','Sites with consistent independent pressure and photon evidence')

    def pressure_uncertainty(capture,options,other):
        result = pressure_errors.trace_budget(capture,options,other)
        _,area = zone(capture,options)
        views = (
            raster('pressure-dominant-uncertainty','Dominant measured pressure uncertainty source','class',result.primary_variance,area,'zones',(0,4)),
            raster('pressure-detector-noise','Photon and detector component of pressure uncertainty','kPa',result.detector_noise,result.flags),
            raster('pressure-gauge-noise','Independently gauged coefficient uncertainty','kPa',result.calibration_noise,result.flags),
            raster('pressure-thermometer-noise','Actual film thermometer pressure uncertainty','kPa',result.thermometer_noise,result.flags),
            raster('pressure-composition-noise','Independent gas composition pressure uncertainty','kPa',result.oxygen_noise,result.flags),
        )
        return output(views,result.report,'fits_requested_local_uncertainty_pixels','Native pressure cells within the measured uncertainty target')

    def pressure_responsivity(capture,options,other):
        result,qualified,report = pressure_errors.pressure_slope(capture,options,other)
        layers = (raster('physical-optical-responsivity','Fitted optical response per unit total pressure','signal/kPa',result.pressure_sensitivity,result.flags),
                  raster('native-responsivity-qualified','Conditional response to physical chamber pressure','class',qualified,result.flags,'zones',(0,1)),
                  raster('pressure-dominant-uncertainty','Largest physically propagated pressure uncertainty','class',result.primary_variance,result.flags,'zones',(0,4)))
        return output(layers,report,'actual_optical_sensitivity_qualified_pixels','Original pixels sufficiently sensitive to actual pressure')

    return MappingProxyType({
        'gate-schedule':('Original shutter support map','Optics','Observe true gate duration, clipped codes and shutter gaps.',schedule,'none'),
        'held-gate':('Independent optical gate check','Optics','Compare one physically unused gate with its predicted finite-window count.',unused_gate,'none'),
        'tap-check':('Independent gauge reference at native sites','Verify','Compare actual optical pressure with the separate local reference gauge.',pressure_gauge,'optional'),
        'pressure-transect':('Physical pressure transect','Pressure','Read original, independently supported chamber pressure along a measured film line.',transect,'optional'),
        'pressure-zones':('Observed pressure bands and areas','Pressure','Locate connected regions that physically support a named pressure band.',pressure_zones,'optional'),
        'reference-domain':('True pressure calibration domain','Verify','Compare original uncertainty bounds with the actual gauged support polygon.',certified_domain,'optional'),
        'nearby-refs':('Nearby optical calibration standards','Verify','Read which actually gauged temperature-pressure conditions support each native location.',calibrated_density,'optional'),
        'standard-jackknife':('Independent standard influence','Verify','Leave out actual pressure gauges, then check the held native chamber observations.',standard_jackknife,'optional'),
        'pressure-interval':('Absolute pressure interval receipt','Pressure','Use independent mole fractions and optical uncertainties to classify actual pressure limits.',ratio_interval,'optional'),
        'nominal-mixture':('Measured versus nominal gas mixture','Pressure','Quantify the pressure change that would be lost by assuming a fixed oxygen fraction.',nominal_mix,'optional'),
        'sealed-cell-regions':('Separately measured sealed chamber cells','Pressure','Report actual whole and oxygen-only pressure separately for specified native cells.',sealed_cells,'optional'),
        'pressure-stability':('Coating brightness at independently fixed pressure','Verify','Compare gated light, reference color, and separate absolute pressure after another actual visit.',optical_loss,'required'),
        'dose-ledger':('Excitation dose stability at a known pressure','Optics','Compare independently recorded optical doses while the actual pressure remains fixed.',dose_ledger,'none'),
        'sensor-clock':('Independent thermometer and oxygen clocks','Native','Check true sensor contributions using their physical timestamps and masks.',sensor_clocks,'none'),
        'sensor-return':('Independent film environment return','Verify','Compare the original temperature and gas-fraction evidence of two separately measured visits.',environment_return,'required'),
        'model-comparison':('Alternative monotone pressure calibration','Verify','Compare two pressure-response models with independent absolute gauge evidence.',fits,'optional'),
        'temperature-at-gauge':('Thermometer audit at an actual pressure tap','Verify','Check the optical temperature implied by a separate gauge against the native thermometer.',tap_thermometer,'optional'),
        'thermal-slope':('Pressure sensitivity by film temperature','Pressure','Calculate the local pressure consequence of a truly independently measured temperature shift.',temperature_slope,'optional'),
        'pressure-timeline':('Measured native pressure timeline','Motion','Track supported film pressure states on the same actual independent gauge chronology.',time_profile,'optional'),
        'repeat-lag':('Independent coating response return','Motion','Compare temporal film response only after checking both independent pressure step amplitudes.',lag_return,'required'),
        'fuse-pressure':('Joint pressure with common sensor uncertainty','Verify','Compare optical methods, keeping the shared thermometer and gas-sensor covariance.',channel_intersection,'optional'),
        'channel-covariance':('Independent optical pressure discrepancy','Verify','Read disagreement after the actual shared thermometer and composition uncertainty.',discordant_channels,'optional'),
        'pressure-gradient':('Supported native pressure gradient','Pressure','Compute physical pressure differences without bridging unsupported detector cells.',native_gradient,'optional'),
        'regional-pressure':('Compare physical pressure regions','Pressure','Compare real robust local pressure and independent original coverage.',regional_pressure,'optional'),
        'camera-reference':('Independent detector reference check','Native','Predict a held original dark or flat frame with its original camera noise.',camera_reference,'none'),
        'detector-censoring':('Original detector ADC operating range','Native','Distinguish truly measured digital clipping from original missingness.',adc_limit,'none'),
        'pressure-change-causes':('Separate pressure and oxygen fraction changes','Verify','Reconcile two separately observed optical pressure and gas states on their physical native grid.',separate_causes,'required'),
        'pressure-forward-gate':('Independently gauged pressure predicts a held gate','Verify','Use true pressure, oxygen and temperature to predict an actual unused camera exposure.',forward_gate,'optional'),
        'pressure-joint-gate':('Joint pressure gauge and withheld exposure','Verify','Read the independently measured native gauge and predicted optical gate together.',forward_joint,'optional'),
        'pressure-error-budget':('Measured pressure uncertainty budget','Pressure','Report actual optical, gauge, thermometer and oxygen sensitivity contributions.',pressure_uncertainty,'optional'),
        'pressure-responsivity':('Physical optical pressure responsivity','Pressure','Measure the conditional per-pixel response when actual absolute pressure changes.',pressure_responsivity,'optional'),
        'edge-mixing':('Optical mixing at a gauged pressure boundary','Verify','Compare two known chamber optical responses against a withheld true gate.',boundary,'optional'),
    })
