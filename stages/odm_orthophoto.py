import os
import shutil

from modules import io
from modules import log
from modules import system
from modules import context
from modules import types
from modules import gsd
from modules import orthophoto
from modules.osfm import is_submodel
from modules.concurrency import get_max_memory_mb
from modules.cutline import compute_cutline
from modules.utils import double_quote
from modules import pseudogeo
from modules.multispectral import get_primary_band_name
from modules import wire_paint
from modules import wire_fill
from modules import vehicle_boxes
from modules.run_timing import timing as run_timing


class ODMOrthoPhotoStage(types.ODM_Stage):
    def process(self, args, outputs):
        tree = outputs['tree']
        reconstruction = outputs['reconstruction']

        # define paths and create working directories
        system.mkdir_p(tree.odm_orthophoto)

        if args.skip_orthophoto:
            log.WARNING("--skip-orthophoto is set, no orthophoto will be generated")
            return

        if not io.file_exists(tree.odm_orthophoto_tif) or self.rerun():

            resolution = gsd.cap_resolution(args.orthophoto_resolution, tree.opensfm_reconstruction,
                                            ignore_gsd=args.ignore_gsd,
                                            ignore_resolution=(not reconstruction.is_georeferenced()) and args.ignore_gsd,
                                            has_gcp=reconstruction.has_gcp())

            # odm_orthophoto definitions
            kwargs = {
                'odm_ortho_bin': context.odm_orthophoto_path,
                'log': tree.odm_orthophoto_log,
                'ortho': tree.odm_orthophoto_render,
                'corners': tree.odm_orthophoto_corners,
                'res': 1.0 / (resolution/100.0),
                'bands': '',
                'depth_idx': '',
                'inpaint': '',
                'utm_offsets': '',
                'a_srs': '',
                'vars': '',
                'gdal_configs': '--config GDAL_CACHEMAX %s' % (get_max_memory_mb() * 1024 * 1024)
            }

            models = []

            if args.use_3dmesh:
                base_dir = tree.odm_texturing
            else:
                base_dir = tree.odm_25dtexturing
                
            model_file = tree.odm_textured_model_obj

            if reconstruction.multi_camera:
                for band in reconstruction.multi_camera:
                    primary = band['name'] == get_primary_band_name(reconstruction.multi_camera, args.primary_band)
                    subdir = ""
                    if not primary:
                        subdir = band['name'].lower()
                    models.append(os.path.join(base_dir, subdir, model_file))
                kwargs['bands'] = '-bands %s' % (','.join([double_quote(b['name']) for b in reconstruction.multi_camera]))

                # If a RGB band is present, 
                # use bit depth of the first non-RGB band
                depth_idx = None
                all_bands = [b['name'].lower() for b in reconstruction.multi_camera]
                for b in ['rgb', 'redgreenblue']:
                    if b in all_bands:
                        for idx in range(len(all_bands)):
                            if all_bands[idx] != b:
                                depth_idx = idx
                                break
                        break
                
                if depth_idx is not None:
                    kwargs['depth_idx'] = '-outputDepthIdx %s' % depth_idx
            else:
                models.append(os.path.join(base_dir, model_file))

                # Perform edge inpainting on georeferenced RGB datasets
                if reconstruction.is_georeferenced():
                    kwargs['inpaint'] = "-inpaintThreshold 1.0"

                # Thermal dataset with single band
                if reconstruction.photos[0].band_name.upper() == "LWIR":
                    kwargs['bands'] = '-bands lwir'

            kwargs['models'] = ','.join(map(double_quote, models))

            if reconstruction.is_georeferenced():
                orthophoto_vars = orthophoto.get_orthophoto_vars(args)
                kwargs['utm_offsets'] = "-utm_north_offset %s -utm_east_offset %s" % (reconstruction.georef.utm_north_offset, reconstruction.georef.utm_east_offset)
                kwargs['a_srs'] = "-a_srs \"%s\"" % reconstruction.georef.proj4()
                kwargs['vars'] = ' '.join(['-co %s=%s' % (k, orthophoto_vars[k]) for k in orthophoto_vars])
                kwargs['ortho'] = tree.odm_orthophoto_tif # Render directly to final file

            # run odm_orthophoto
            log.INFO('Creating GeoTIFF')
            system.run('"{odm_ortho_bin}" -inputFiles {models} '
                       '-logFile "{log}" -outputFile "{ortho}" -resolution {res} -verbose '
                       '-outputCornerFile "{corners}" {bands} {depth_idx} {inpaint} '
                       '{utm_offsets} {a_srs} {vars} {gdal_configs} '.format(**kwargs), env_vars={'OMP_NUM_THREADS': args.max_concurrency})

            # [PATCH12] the ground painted pixel by pixel from the photos without a wire there (needs PATCH8's masks)
            if reconstruction.is_georeferenced() and not reconstruction.multi_camera and not args.use_3dmesh:
                undistorted = os.path.dirname(tree.opensfm_reconstruction_nvm)
                masks_file = os.path.join(undistorted, "wire_masks.bin")
                ground_file = os.path.join(undistorted, "wire_masks_ground.bin")
                if args.orthophoto_keep_wires:
                    log.INFO("[PATCH12] orthophoto-keep-wires is set: the ground is left as texturing painted it")
                    if args.orthophoto_fill_wires:
                        log.INFO("[PATCH21] orthophoto-keep-wires is set: the thin light wires are left as well")
                elif not (io.file_exists(masks_file) and io.file_exists(ground_file)):
                    log.INFO("[PATCH12] No wire masks of this run: the ground is left as texturing painted it")
                else:
                    boxes_file = os.path.join(undistorted, "vehicle_boxes.txt")
                    if args.orthophoto_keep_vehicles or not vehicle_boxes.is_current(boxes_file, tree.opensfm_reconstruction_nvm):
                        boxes_file = None
                    # [PATCH21] keeps PATCH12's clean median per tile, to fill the thin light wires that are left
                    median_cache = os.path.join(tree.odm_orthophoto, "wire_median_cache") if args.orthophoto_fill_wires else None
                    if median_cache and os.path.isdir(median_cache):
                        shutil.rmtree(median_cache)
                    try:
                        with run_timing.measure('[PATCH12] ground pixel by pixel'):
                            wire_paint.paint(tree.odm_orthophoto_tif, tree.opensfm_reconstruction_nvm, tree.odm_25dmesh,
                                             masks_file, ground_file, boxes_file,
                                             None if args.orthophoto_mix_surveys else os.path.join(tree.odm_25dtexturing, "view_surveys.txt"),
                                             reconstruction.georef.utm_east_offset, reconstruction.georef.utm_north_offset,
                                             args.survey_max_angle, args.max_concurrency, log, median_cache=median_cache)
                    except Exception as e:
                        log.WARNING("[PATCH12] Cannot paint the ground pixel by pixel, the orthophoto stays as texturing "
                                    "made it: %s" % str(e))
                    if median_cache:
                        try:
                            os.makedirs(tree.odm_report, exist_ok=True)
                            with run_timing.measure('[PATCH21] thin light wires'):
                                wire_fill.fill(tree.odm_orthophoto_tif, ground_file, median_cache,
                                               os.path.join(tree.odm_report, "wire_fill.tif"),
                                               reconstruction.georef.utm_east_offset, reconstruction.georef.utm_north_offset,
                                               args.max_concurrency, log)
                        except Exception as e:
                            log.WARNING("[PATCH21] Cannot fill the thin light wires, the orthophoto stays as PATCH12 made "
                                        "it: %s" % str(e))
                        finally:
                            shutil.rmtree(median_cache, ignore_errors=True)

            # Create georeferenced GeoTiff
            if reconstruction.is_georeferenced():
                bounds_file_path = os.path.join(tree.odm_georeferencing, 'odm_georeferenced_model.bounds.gpkg')
                    
                # Cutline computation, before cropping
                # We want to use the full orthophoto, not the cropped one.
                submodel_run = is_submodel(tree.opensfm)
                if args.orthophoto_cutline:
                    cutline_file = os.path.join(tree.odm_orthophoto, "cutline.gpkg")

                    compute_cutline(tree.odm_orthophoto_tif, 
                                    bounds_file_path,
                                    cutline_file,
                                    args.max_concurrency,
                                    scale=0.25)
                    
                    if submodel_run:
                        orthophoto.compute_mask_raster(tree.odm_orthophoto_tif, cutline_file, 
                                            os.path.join(tree.odm_orthophoto, "odm_orthophoto_cut.tif"),
                                            blend_distance=20, only_max_coords_feature=True)
                    else:
                        log.INFO("Not a submodel run, skipping mask raster generation")

                orthophoto.post_orthophoto_steps(args, bounds_file_path, tree.odm_orthophoto_tif, tree.orthophoto_tiles, resolution, 
                    reconstruction, tree, not outputs["large"])

                # Generate feathered orthophoto also
                if args.orthophoto_cutline and submodel_run:
                    orthophoto.feather_raster(tree.odm_orthophoto_tif, 
                            os.path.join(tree.odm_orthophoto, "odm_orthophoto_feathered.tif"),
                            blend_distance=20
                        )

            else:
                if io.file_exists(tree.odm_orthophoto_render):
                    pseudogeo.add_pseudo_georeferencing(tree.odm_orthophoto_render)
                    log.INFO("Renaming %s --> %s" % (tree.odm_orthophoto_render, tree.odm_orthophoto_tif))
                    os.replace(tree.odm_orthophoto_render, tree.odm_orthophoto_tif)
                else:
                    log.WARNING("Could not generate an orthophoto (it did not render)")
        else:
            log.WARNING('Found a valid orthophoto in: %s' % tree.odm_orthophoto_tif)

        if io.file_exists(tree.odm_orthophoto_render):
            os.remove(tree.odm_orthophoto_render)
