import os, shutil, sys

from modules import log
from modules import io
from modules import system
from modules import context
from modules import types
from modules.multispectral import get_primary_band_name
from modules.photo import find_largest_photo_dim
from modules.objpacker import obj_pack
from modules import gcp_texture
from modules import vehicle_boxes
from modules import wire_masks
from modules import wire_ground
from modules import hidden_views
from modules import surveys
from modules import ai
from modules.run_timing import timing as run_timing

class ODMMvsTexStage(types.ODM_Stage):
    def process(self, args, outputs):
        tree = outputs['tree']
        reconstruction = outputs['reconstruction']

        max_dim = find_largest_photo_dim(reconstruction.photos)
        max_texture_size = 8 * 1024 # default

        if max_dim > 8000:
            log.INFO("Large input images (%s pixels), increasing maximum texture size." % max_dim)
            max_texture_size *= 3

        class nonloc:
            runs = []

        def add_run(nvm_file, primary=True, band=None):
            subdir = ""
            if not primary and band is not None:
                subdir = band
            
            if not args.skip_3dmodel and (primary or args.use_3dmesh):
                nonloc.runs += [{
                    'out_dir': os.path.join(tree.odm_texturing, subdir),
                    'model': tree.odm_mesh,
                    'nadir': False,
                    'primary': primary,
                    'nvm_file': nvm_file,
                    'labeling_file': os.path.join(tree.odm_texturing, "odm_textured_model_geo_labeling.vec") if subdir else None
                }]

            if not args.use_3dmesh:
                nonloc.runs += [{
                    'out_dir': os.path.join(tree.odm_25dtexturing, subdir),
                    'model': tree.odm_25dmesh,
                    'nadir': True,
                    'primary': primary,
                    'nvm_file': nvm_file,
                    'labeling_file': os.path.join(tree.odm_25dtexturing, "odm_textured_model_geo_labeling.vec") if subdir else None
                }]

        if reconstruction.multi_camera:

            for band in reconstruction.multi_camera:
                primary = band['name'] == get_primary_band_name(reconstruction.multi_camera, args.primary_band)
                nvm_file = os.path.join(tree.opensfm, "undistorted", "reconstruction_%s.nvm" % band['name'].lower())
                add_run(nvm_file, primary, band['name'].lower())
            
            # Sort to make sure primary band is processed first
            nonloc.runs.sort(key=lambda r: r['primary'], reverse=True)
        else:
            add_run(tree.opensfm_reconstruction_nvm)
        
        progress_per_run = 100.0 / len(nonloc.runs)
        progress = 0.0

        # [PATCH10] the surveys (months) of the photos; with more than one, each spot is painted from the newest
        survey_of, survey_labels = surveys.survey_ranks(reconstruction)
        several_surveys = len(survey_labels) > 1 and not args.orthophoto_mix_surveys and not reconstruction.multi_camera
        if len(survey_labels) > 1 and args.orthophoto_mix_surveys:
            log.INFO("[PATCH10] orthophoto-mix-surveys is set: the %d surveys (%s) are textured together" % (len(survey_labels), ", ".join(survey_labels)))

        # [PATCH7] the vehicles and people in the photos of the primary band, found once for all its texturing runs and
        # reused while the undistorted photos stay the same
        masked_boxes_file = None
        primary_nvm = next((r['nvm_file'] for r in nonloc.runs if r['primary']), None)
        to_texture = any(not io.file_exists(os.path.join(r['out_dir'], tree.odm_textured_model_obj)) or self.rerun()
                         for r in nonloc.runs if r['primary'])
        if not to_texture:
            pass
        elif args.orthophoto_keep_vehicles:
            log.INFO("[PATCH7] orthophoto-keep-vehicles is set: vehicles and people are textured as the photos show them")
        elif primary_nvm is not None:
            masked_boxes_file = os.path.join(os.path.dirname(primary_nvm), "vehicle_boxes.txt")
            if vehicle_boxes.is_current(masked_boxes_file, primary_nvm):
                log.INFO("[PATCH7] Using the vehicles and people found earlier for these photos: %s" % masked_boxes_file)
            else:
                models = [ai.get_model(vehicle_boxes.MODEL_NAMESPACE, url, vehicle_boxes.MODEL_VERSION, name=name)
                          for name, url, _ in vehicle_boxes.MODELS]
                if any(m is None for m in models):
                    raise system.ExitException("[PATCH7] Cannot load the YOLOX models to keep vehicles and people out of the "
                                               "orthophoto. Rerun from mvs_texturing once they can be loaded, or set "
                                               "--orthophoto-keep-vehicles to texture without")
                log.INFO("[PATCH7] Looking for vehicles and people in the photos")
                with run_timing.measure('[PATCH7] vehicles and people'):
                    vehicle_boxes.write_boxes(masked_boxes_file, primary_nvm, models, args.max_concurrency, log)

        # [PATCH8] the overhead wires in the photos of the primary band, found on the 2.5D mesh the orthophoto is painted on,
        # once, and reused while the undistorted photos and the mesh stay the same
        masked_ground_file = None
        nadir_run = next((r for r in nonloc.runs if r['primary'] and r['nadir']), None)
        if nadir_run is None or not (not io.file_exists(os.path.join(nadir_run['out_dir'], tree.odm_textured_model_obj)) or self.rerun()):
            pass
        elif args.orthophoto_keep_wires:
            log.INFO("[PATCH8] orthophoto-keep-wires is set: overhead wires are textured as the photos show them")
        else:
            masked_ground_file = os.path.join(os.path.dirname(nadir_run['nvm_file']), "wire_masks.bin")
            ranks = wire_masks.view_ranks(nadir_run['nvm_file'], survey_of) if several_surveys else None
            if wire_masks.is_current(masked_ground_file, [nadir_run['nvm_file'], nadir_run['model']], ranks):
                log.INFO("[PATCH8] Using the overhead wires found earlier for these photos: %s" % masked_ground_file)
            else:
                with run_timing.measure('[PATCH8] overhead wires'):
                    wire_masks.write_masks(masked_ground_file, nadir_run['nvm_file'], nadir_run['model'], args.max_concurrency, log, ranks)
            # roofs and roof edges left out of the masks (wire_ground.py): wires are kept out on the ground only
            ground_file = os.path.join(os.path.dirname(nadir_run['nvm_file']), "wire_masks_ground.bin")
            smrf = (args.smrf_scalar, args.smrf_slope, args.smrf_threshold, args.smrf_window)
            if wire_ground.is_current(ground_file, [masked_ground_file, nadir_run['model'], tree.filtered_point_cloud], smrf):
                log.INFO("[PATCH8] Using the roofs found earlier: %s" % ground_file)
                masked_ground_file = ground_file
            else:
                with run_timing.measure('[PATCH8] roofs left out'):
                    if wire_ground.write_cleared(ground_file, masked_ground_file, nadir_run['model'], tree.filtered_point_cloud,
                                                 smrf, args.max_concurrency, log):
                        masked_ground_file = ground_file

        # [PATCH19] the ground under the 2.5D mesh, for texrecon: only faces within 1 m of it lose the photos in which a
        # roof or a wall stands between them and the camera (modules/hidden_views.py); PATCH8's ground grid is reused
        ground_grid_file = None
        if nadir_run is not None and (not io.file_exists(os.path.join(nadir_run['out_dir'], tree.odm_textured_model_obj)) or self.rerun()):
            undistorted = os.path.dirname(nadir_run['nvm_file'])
            ground_grid_file = os.path.join(undistorted, hidden_views.GRID_FILE)
            smrf = (args.smrf_scalar, args.smrf_slope, args.smrf_threshold, args.smrf_window)
            try:
                with run_timing.measure('[PATCH19] ground grid'):
                    if not hidden_views.write_ground_grid(ground_grid_file, tree.filtered_point_cloud,
                                                          os.path.join(undistorted, "wire_masks_ground.tif"), smrf, log):
                        ground_grid_file = None
            except Exception as e:
                log.WARNING("[PATCH19] Cannot make the ground grid (%s): only faces within 30 deg of level lose the photos a roof hides" % str(e))
                ground_grid_file = None
        env_vars = {}
        if sys.platform == 'win32':
            env_vars['MIMALLOC_PURGE_DECOMMITS'] = '0'

        for r in nonloc.runs:
            if not io.dir_exists(r['out_dir']):
                system.mkdir_p(r['out_dir'])

            odm_textured_model_obj = os.path.join(r['out_dir'], tree.odm_textured_model_obj)
            unaligned_obj = io.related_file_path(odm_textured_model_obj, postfix="_unaligned")

            if not io.file_exists(odm_textured_model_obj) or self.rerun():
                log.INFO('Writing MVS Textured file in: %s'
                              % odm_textured_model_obj)

                if os.path.isfile(unaligned_obj):
                    os.unlink(unaligned_obj)

                # Format arguments to fit Mvs-Texturing app
                skipGlobalSeamLeveling = ""
                keepUnseenFaces = ""
                nadir = ""

                if args.texturing_skip_global_seam_leveling:
                    skipGlobalSeamLeveling = "--skip_global_seam_leveling"
                if args.texturing_keep_unseen_faces:
                    keepUnseenFaces = "--keep_unseen_faces"
                if (r['nadir']):
                    nadir = '--nadir_mode'
                    # [PATCH11] in nadir mode texrecon paints a steep face (a wall the 2.5D mesh made a slope) only from its
                    # photos within 3 deg of its most straight-down one; this line also gives a build its patch level 11
                    log.INFO("[PATCH11] Steep faces of the 2.5D mesh painted from their most straight-down photos only")

                # PATCH4: the orthophoto shows every GCP from one of the photos it is marked in
                # [PATCH10] from the newest survey with a good photo; an older survey's square gets gcp-texture-size-older
                ortho_run = r['primary'] and (r['nadir'] or args.use_3dmesh)
                forcedViews = ""
                if ortho_run and (args.gcp_texture_size > 0 or (several_surveys and args.gcp_texture_size_older > 0)) and reconstruction.has_gcp():
                    forced_views_file = os.path.join(r['out_dir'], "gcp_forced_views.txt")
                    try:
                        if gcp_texture.write_forced_views(forced_views_file, reconstruction, tree.dataset_raw, r['nvm_file'],
                                                          args.gcp_texture_size, args.max_concurrency,
                                                          survey_of=survey_of if several_surveys else None, labels=survey_labels,
                                                          size_older=args.gcp_texture_size_older, min_score=args.gcp_texture_min_score,
                                                          max_angle=args.survey_max_angle) > 0:
                            forcedViews = '--forced_views="%s"' % forced_views_file
                    except Exception as e:
                        log.WARNING("[PATCH4] Cannot choose the GCP photos, texturing as usual: %s" % str(e))

                # [PATCH10] the survey and role (edge / reserve) of every photo, for texrecon
                viewSurveys = ""
                if r['primary'] and several_surveys:
                    view_surveys_file = os.path.join(r['out_dir'], "view_surveys.txt")
                    try:
                        if surveys.write_view_surveys(view_surveys_file, reconstruction, r['nvm_file'], r['model'],
                                                      args.survey_max_angle, log) > 1:
                            viewSurveys = '--view_surveys="%s" --survey_max_angle=%s' % (view_surveys_file, args.survey_max_angle)
                    except Exception as e:
                        log.WARNING("[PATCH10] Cannot work out the surveys of the photos, texturing them together: %s" % str(e))

                # mvstex definitions
                kwargs = {
                    'bin': context.mvstex_path,
                    'out_dir': os.path.join(r['out_dir'], "odm_textured_model_geo"),
                    'model': r['model'],
                    'dataTerm': 'gmi',
                    'outlierRemovalType': 'gauss_clamping',
                    'skipGlobalSeamLeveling': skipGlobalSeamLeveling,
                    'keepUnseenFaces': keepUnseenFaces,
                    'toneMapping': 'none',
                    'nadirMode': nadir,
                    'numThreads': '--num_threads=%s' % args.max_concurrency,
                    'maxTextureSize': '--max_texture_size=%s' % max_texture_size,
                    'nvm_file': r['nvm_file'],
                    'intermediate': '--no_intermediate_results' if (r['labeling_file'] or not reconstruction.multi_camera) else '',
                    'labelingFile': '-L "%s"' % r['labeling_file'] if r['labeling_file'] else '',
                    'forcedViews': forcedViews,
                    'maskedBoxes': '--masked_boxes="%s"' % masked_boxes_file if (r['primary'] and masked_boxes_file) else '',
                    'maskedGround': '--masked_ground="%s"' % masked_ground_file if (r['primary'] and r['nadir'] and masked_ground_file) else '',
                    'viewSurveys': viewSurveys,
                    'writeLabeling': '--write_labeling' if ortho_run else '',
                    # [PATCH19] the ground for the hidden photos (texrecon runs PATCH19 in nadir mode by itself)
                    'groundGrid': '--ground_grid="%s"' % ground_grid_file if (r['primary'] and r['nadir'] and ground_grid_file) else '',
                    # [PATCH18] texrecon packs the texture patches as 16-bit and writes each atlas as soon as it is full
                    # (on by default; texrecon --no_patch18 switches it off): Alfonso Tabora peak 176.3 -> 134.7 GiB
                }

                mvs_tmp_dir = os.path.join(r['out_dir'], 'tmp')

                # mvstex creates a tmp directory, so make sure it is empty
                if io.dir_exists(mvs_tmp_dir):
                    log.INFO("Removing old tmp directory {}".format(mvs_tmp_dir))
                    shutil.rmtree(mvs_tmp_dir)

                # run texturing binary
                system.run('"{bin}" "{nvm_file}" "{model}" "{out_dir}" '
                        '-d {dataTerm} -o {outlierRemovalType} '
                        '-t {toneMapping} '
                        '{intermediate} '
                        '{skipGlobalSeamLeveling} '
                        '{keepUnseenFaces} '
                        '{nadirMode} '
                        '{labelingFile} '
                        '{forcedViews} '
                        '{maskedBoxes} '
                        '{maskedGround} '
                        '{viewSurveys} '
                        '{groundGrid} '
                        '{writeLabeling} '
                        '{numThreads} '
                        '{maxTextureSize} '.format(**kwargs), env_vars=env_vars)

                # [PATCH10] which survey, day and flight painted which ground: odm_report/orthophoto_sources.gpkg
                if ortho_run:
                    try:
                        if not io.dir_exists(tree.odm_report):
                            system.mkdir_p(tree.odm_report)
                        surveys.write_sources(os.path.join(tree.odm_report, surveys.SOURCES_FILE),
                                              os.path.join(r['out_dir'], "odm_textured_model_geo"), reconstruction, log)
                    except Exception as e:
                        log.WARNING("[PATCH10] Cannot write the source layer of the orthophoto: %s" % str(e))

                if r['primary'] and (not r['nadir'] or args.skip_3dmodel):
                    # Single material?
                    if args.texturing_single_material:
                        log.INFO("Packing to single material")

                        packed_dir = os.path.join(r['out_dir'], 'packed')
                        if io.dir_exists(packed_dir):
                            log.INFO("Removing old packed directory {}".format(packed_dir))
                            shutil.rmtree(packed_dir)
                        
                        try:
                            obj_pack(os.path.join(r['out_dir'], tree.odm_textured_model_obj), packed_dir, _info=log.INFO)
                            
                            # Move packed/* into texturing folder
                            system.delete_files(r['out_dir'], (".vec", ))
                            system.move_files(packed_dir, r['out_dir'])
                            if os.path.isdir(packed_dir):
                                os.rmdir(packed_dir)
                        except Exception as e:
                            log.WARNING(str(e))


                # Backward compatibility: copy odm_textured_model_geo.mtl to odm_textured_model.mtl
                # for certain older WebODM clients which expect a odm_textured_model.mtl
                # to be present for visualization
                # We should remove this at some point in the future
                geo_mtl = os.path.join(r['out_dir'], 'odm_textured_model_geo.mtl')
                if io.file_exists(geo_mtl):
                    nongeo_mtl = os.path.join(r['out_dir'], 'odm_textured_model.mtl')
                    shutil.copy(geo_mtl, nongeo_mtl)

                progress += progress_per_run
                self.update_progress(progress)
            else:
                log.WARNING('Found a valid texture file in: %s'
                                % odm_textured_model_obj)
        
        if args.optimize_disk_space:
            for r in nonloc.runs:
                if io.file_exists(r['model']):
                    os.remove(r['model'])
            
            undistorted_images_path = os.path.join(tree.opensfm, "undistorted", "images")
            if io.dir_exists(undistorted_images_path):
                shutil.rmtree(undistorted_images_path)

