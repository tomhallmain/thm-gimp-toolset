"""
GIMP API interaction utilities.

This module provides helper functions for common GIMP operations
like saving layers, creating selections, and loading images.
"""

import os
import array
from gi.repository import Gimp, GObject, Gio, GLib, Gegl

from ..utils.logging_setup import get_logger

logger = get_logger("plugin.gimp_bridge")


class GimpBridge:
    """Bridge class for GIMP API interactions."""

    @staticmethod
    def _get_pdb():
        """Get the GIMP PDB (Procedure Database) instance."""
        return Gimp.get_pdb()

    @staticmethod
    def save_layer_to_file(image, drawable, file_path):
        """
        Save a GIMP layer to a PNG file.
        
        Args:
            image: GIMP image object
            drawable: GIMP drawable object (layer)
            file_path: Path to save the file
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.debug(f"Saving layer to file: {file_path}")
            
            # Method 1: Try the simplest approach first - export the drawable directly
            pdb = GimpBridge._get_pdb()
            export_proc = pdb.lookup_procedure("file-png-export")
            
            if not export_proc:
                logger.error("Procedure 'file-png-export' not found")
                return False
            
            # Create a simple export config
            export_config = export_proc.create_config()
            export_config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
            export_config.set_property("image", image)
            
            # Some versions of GIMP require drawable to be set
            try:
                export_config.set_property("drawable", drawable)
            except:
                pass  # Some versions don't have this property
            
            gio_file = Gio.File.new_for_path(file_path)
            export_config.set_property("file", gio_file)
            
            # Set PNG options
            try:
                export_config.set_property("compression", 0)  # No compression for speed
                export_config.set_property("interlaced", False)
                export_config.set_property("save-transparent", True)
            except Exception as e:
                logger.debug(f"Could not set some PNG properties: {e}")
            
            # Run export
            export_result = export_proc.run(export_config)
            
            success = False
            if export_result and export_result.length() > 0:
                status = export_result.index(0)
                if status == Gimp.PDBStatusType.SUCCESS and os.path.exists(file_path):
                    # Validate the saved image is not blank
                    if GimpBridge._validate_saved_image(file_path):
                        logger.info(f"Successfully saved layer to: {file_path}")
                        success = True
                    else:
                        logger.error(f"Saved image appears to be blank: {file_path}")
                        success = False
                else:
                    logger.error(f"Export failed with status: {status}")
                    success = False
            
            return success
            
        except Exception as e:
            logger.error(f"Error saving layer to file: {e}", exc_info=True)
            return False
    
    @staticmethod
    def _validate_saved_image(file_path):
        """
        Validate that a saved image file is not blank.
        
        Args:
            file_path: Path to the image file
            
        Returns:
            True if image appears valid (not blank), False otherwise
        """
        try:
            from PIL import Image
            import numpy as np
            
            img = Image.open(file_path)
            width, height = img.size
            
            if width == 0 or height == 0:
                logger.warning(f"Image has zero dimensions: {width}x{height}")
                return False
            
            # Convert to grayscale to check content
            img_gray = img.convert('L')
            pixels = np.array(img_gray)
            
            # Check if image is mostly one color (likely blank)
            pixel_values = pixels.flatten()
            unique_values = len(np.unique(pixel_values))
            
            # If there are very few unique pixel values, it might be blank
            if unique_values < 10:
                # Check if it's all the same color
                if np.std(pixel_values) < 5:
                    logger.warning(f"Image appears to be blank (all pixels similar): {file_path}")
                    return False
            
            # Check if image has reasonable variance (not all black or all white)
            mean_value = np.mean(pixel_values)
            std_value = np.std(pixel_values)
            
            # If mean is extreme and std is low, it's likely blank
            if (mean_value < 10 or mean_value > 245) and std_value < 10:
                logger.warning(f"Image appears to be blank (mean={mean_value:.1f}, std={std_value:.1f}): {file_path}")
                return False
            
            logger.debug(f"Image validation passed: {width}x{height}, mean={mean_value:.1f}, std={std_value:.1f}, unique={unique_values}")
            return True
            
        except Exception as e:
            logger.warning(f"Could not validate image (assuming valid): {e}")
            # If validation fails, assume it's valid (don't block on validation errors)
            return True

    @staticmethod
    def create_selection_from_polygons(image, polygons, operation=Gimp.ChannelOps.ADD):
        """
        Create a GIMP selection from polygon coordinates.

        Args:
            image: GIMP image object
            polygons: List of polygons, where each polygon is a list of (x, y) tuples
            operation: Selection operation (ADD, SUBTRACT, REPLACE, INTERSECT)
                      Default is ADD to combine multiple polygons

        Raises:
            ValueError: If polygons list is empty or invalid
            RuntimeError: If selection creation fails
        """
        if not polygons:
            raise ValueError("Cannot create selection from empty polygon list")

        if not image:
            raise ValueError("Invalid image object")

        valid_polygons = [p for p in polygons if p and len(p) >= 3]
        if not valid_polygons:
            raise ValueError("No valid polygons (need at least 3 points each)")

        try:
            pdb = GimpBridge._get_pdb()

            # Get the procedure
            procedure = pdb.lookup_procedure("gimp-image-select-polygon")
            if not procedure:
                logger.error("Procedure 'gimp-image-select-polygon' not found in PDB")
                # Try alternative name for GIMP 3.0
                procedure = pdb.lookup_procedure("plug-in-sel2poly")
                if not procedure:
                    raise RuntimeError("Could not find polygon selection procedure")

            # First polygon replaces the selection, subsequent ones add to it
            for i, polygon in enumerate(valid_polygons):
                # Determine operation: first polygon replaces, others add
                op = Gimp.ChannelOps.REPLACE if i == 0 else operation

                # Convert polygon to flat array [x1, y1, x2, y2, ...]
                points = []
                for x, y in polygon:
                    points.append(float(x))
                    points.append(float(y))

                # Create config and run the procedure
                config = procedure.create_config()
                # Note: gimp-image-select-polygon doesn't accept run-mode property
                config.set_property("image", image)
                config.set_property("operation", op)
                config.set_property("num-points", len(polygon))
                
                # For GIMP 3.0, we need to pass points as an array
                # Create a GLib.Array of floats
                points_array = GLib.Array.new(0, False, False, 8)  # 8 bytes per element = double
                for point in points:
                    points_array.append(point)
                
                config.set_property("points", points_array)

                # Run the procedure
                result = procedure.run(config)
                
                if result and result.length() > 0:
                    # In GIMP 3.0, the result value is already the enum
                    status = result.index(0)
                    if status != Gimp.PDBStatusType.SUCCESS:
                        logger.warning(f"Polygon selection procedure returned failure for polygon {i}: {status}")
                else:
                    logger.warning(f"Polygon selection procedure returned empty result for polygon {i}")

        except Exception as e:
            error_msg = f"Failed to create selection from polygons: {e}"
            logger.error(error_msg, exc_info=True)
            raise RuntimeError(error_msg) from e

    @staticmethod
    def create_selection_from_mask(image, mask_path):
        """
        Create a GIMP selection from a mask file.

        This method delegates to the simplified implementation which is
        more reliable for binary masks.

        Args:
            image: GIMP image object
            mask_path: Path to mask image file (grayscale image)
        """
        # Use the simplified method which works well for binary masks
        GimpBridge.create_selection_from_mask_file_simple(image, mask_path)

    @staticmethod
    def load_image_as_layer(image, file_path, layer_name=None):
        """
        Load an image file as a new layer.

        Args:
            image: GIMP image object
            file_path: Path to image file
            layer_name: Optional name for the new layer

        Returns:
            New layer object, or None if failed

        Raises:
            FileNotFoundError: If file doesn't exist
            RuntimeError: If loading fails
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Image file not found: {file_path}")

        if not image:
            raise ValueError("Invalid image object")

        try:
            logger.debug(f"Loading image as layer: {file_path}")
            pdb = GimpBridge._get_pdb()

            # Try to use gimp-file-load-layer procedure
            procedure = pdb.lookup_procedure("gimp-file-load-layer")
            if not procedure:
                logger.error("Procedure 'gimp-file-load-layer' not found in PDB")
                # Try alternative approach: load as new image and then copy layer
                return GimpBridge._load_image_as_layer_alternative(image, file_path, layer_name)
            
            logger.debug("Found procedure: gimp-file-load-layer")
            
            # Create config
            config = procedure.create_config()
            config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
            config.set_property("image", image)
            
            # Use Gio.File for the file parameter
            gio_file = Gio.File.new_for_path(file_path)
            config.set_property("file", gio_file)
            
            # Run the procedure
            result = procedure.run(config)
            
            if result and result.length() > 0:
                # In GIMP 3.0, result[0] is status, result[1] is the layer
                if result.length() > 1:
                    layer = result.index(1)
                else:
                    # Some procedures might return layer directly
                    layer = result.index(0)
                    # Check if it's actually a status enum
                    if isinstance(layer, Gimp.PDBStatusType):
                        logger.error("Procedure returned status instead of layer")
                        return None
                
                if layer and layer_name:
                    try:
                        layer.set_name(layer_name)
                    except Exception as e:
                        logger.debug(f"Could not set layer name: {e}")
                logger.info(f"Successfully loaded layer from: {file_path}")
                return layer
            
            logger.error("Procedure returned no layer")
            return None

        except Exception as e:
            logger.error(f"Error loading image as layer: {e}", exc_info=True)
            # Try alternative approach
            try:
                return GimpBridge._load_image_as_layer_alternative(image, file_path, layer_name)
            except Exception as e2:
                logger.error(f"Alternative loading also failed: {e2}")
                return None

    @staticmethod
    def _load_image_as_layer_alternative(image, file_path, layer_name=None):
        """Alternative method to load image as layer."""
        try:
            pdb = GimpBridge._get_pdb()
            
            # Load as a new image first
            load_proc = pdb.lookup_procedure("file-load")
            if not load_proc:
                raise RuntimeError("Could not find file-load procedure")
            
            config = load_proc.create_config()
            config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
            gio_file = Gio.File.new_for_path(file_path)
            config.set_property("file", gio_file)
            
            result = load_proc.run(config)
            if not result or result.length() == 0:
                raise RuntimeError("Failed to load image file")
            
            # In GIMP 3.0, the result value is already the object
            loaded_image = result.index(0)
            if not loaded_image:
                raise RuntimeError("No image returned from load")
            
            # Get the first layer from the loaded image
            # Use get_layers() for GIMP 3.0
            layers_result = loaded_image.get_layers()
            if isinstance(layers_result, tuple) and len(layers_result) > 0:
                layers = layers_result[0] if len(layers_result[0]) > 0 else []
            else:
                layers = layers_result if isinstance(layers_result, list) else []
            
            if not layers or len(layers) == 0:
                loaded_image.delete()
                raise RuntimeError("Loaded image has no layers")
            
            source_layer = layers[0]
            
            # Create a new layer in the target image
            width = source_layer.get_width()
            height = source_layer.get_height()
            
            # Determine layer type
            try:
                has_alpha = source_layer.has_alpha()
                # Try to determine if it's RGB or grayscale
                base_type = image.get_base_type()
                if base_type == Gimp.ImageBaseType.RGB:
                    layer_type = Gimp.ImageType.RGBA_IMAGE if has_alpha else Gimp.ImageType.RGB_IMAGE
                elif base_type == Gimp.ImageBaseType.GRAY:
                    layer_type = Gimp.ImageType.GRAYA_IMAGE if has_alpha else Gimp.ImageType.GRAY_IMAGE
                else:
                    layer_type = Gimp.ImageType.RGBA_IMAGE  # Default
            except:
                layer_type = Gimp.ImageType.RGBA_IMAGE
            
            new_layer = Gimp.Layer.new(
                image,
                layer_name or source_layer.get_name() or "Loaded Layer",
                width,
                height,
                layer_type,
                100.0,
                Gimp.LayerMode.NORMAL
            )
            image.insert_layer(new_layer, None, 0)
            
            # Copy pixel data using buffer copy (GIMP 3.0 method)
            try:
                src_buffer = source_layer.get_buffer()
                dest_buffer = new_layer.get_buffer()
                dest_buffer.copy(src_buffer)
                new_layer.update(0, 0, width, height)
                logger.debug("Copied pixel data using buffer copy")
            except Exception as e:
                logger.debug(f"Could not copy pixel data using buffer: {e}")
                # Try alternative copy method
                try:
                    source_layer.copy(new_layer)
                    new_layer.update(0, 0, width, height)
                    logger.debug("Copied layer using copy() method")
                except Exception as e2:
                    logger.warning(f"Could not copy layer: {e2}")
            
            # Delete the temporary loaded image
            loaded_image.delete()
            
            return new_layer
            
        except Exception as e:
            logger.error(f"Alternative loading failed: {e}", exc_info=True)
            raise

    @staticmethod
    def create_selection_from_mask_file_simple(image, mask_path):
        """
        Simplified version: Create selection by loading mask and using threshold.

        This is a simpler alternative that loads the mask, converts it to a selection
        using threshold, which works well for binary masks.

        Args:
            image: GIMP image object
            mask_path: Path to mask image file

        Raises:
            FileNotFoundError: If mask file doesn't exist
            RuntimeError: If selection creation fails
        """
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask file not found: {mask_path}")

        if not image:
            raise ValueError("Invalid image object")

        try:
            pdb = GimpBridge._get_pdb()

            # Load the mask as a layer
            layer = GimpBridge.load_image_as_layer(image, mask_path, "Mask")
            if not layer:
                raise RuntimeError("Failed to load mask as layer")

            # In GIMP 3.0, we can create a selection from a channel
            # First, create a channel from the mask layer
            # Then load that channel as a selection
            
            # Try to use gimp-selection-load with a channel
            # For a grayscale mask, we can use the layer's alpha channel or create a channel
            
            # Try multiple approaches to create selection from mask
            
            # APPROACH 1: Channel-based selection (most reliable for binary masks)
            try:
                # Create a channel from the mask layer
                channel_proc = pdb.lookup_procedure("gimp-layer-to-channel")
                if channel_proc:
                    channel_config = channel_proc.create_config()
                    channel_config.set_property("layer", layer)
                    channel_result = channel_proc.run(channel_config)
                    
                    if channel_result and channel_result.length() > 0:
                        channel = channel_result.index(0)
                        
                        # Load the channel as a selection
                        load_proc = pdb.lookup_procedure("gimp-selection-load")
                        if load_proc:
                            load_config = load_proc.create_config()
                            load_config.set_property("channel", channel)
                            load_result = load_proc.run(load_config)
                            
                            # Delete the channel (optional cleanup)
                            try:
                                delete_proc = pdb.lookup_procedure("gimp-item-delete")
                                if delete_proc:
                                    delete_config = delete_proc.create_config()
                                    delete_config.set_property("item", channel)
                                    delete_proc.run(delete_config)
                            except Exception as e:
                                logger.debug(f"Could not delete channel: {e}")
                            
                            logger.info("Successfully created selection from mask via channel method")
                            
                            # Remove the temporary mask layer
                            try:
                                remove_procedure = pdb.lookup_procedure("gimp-image-remove-layer")
                                if remove_procedure:
                                    remove_config = remove_procedure.create_config()
                                    remove_config.set_property("image", image)
                                    remove_config.set_property("layer", layer)
                                    remove_procedure.run(remove_config)
                            except Exception as e:
                                logger.debug(f"Could not remove mask layer: {e}")
                            
                            return
            except Exception as e:
                logger.debug(f"Channel method failed: {e}")
            
            # APPROACH 2: Try contiguous color selection (if channel method failed)
            try:
                procedure = pdb.lookup_procedure("gimp-image-select-contiguous-color")
                if procedure:
                    # Debug: List available properties
                    try:
                        config = procedure.create_config()
                        pspecs = config.list_properties()
                        prop_names = [pspec.name for pspec in pspecs]
                        logger.debug(f"Available properties for gimp-image-select-contiguous-color: {prop_names}")
                    except Exception as e:
                        logger.debug(f"Could not list properties: {e}")
                    
                    config = procedure.create_config()
                    config.set_property("image", image)
                    config.set_property("drawable", layer)
                    
                    # In GIMP 3.0, use Gegl.Color instead of Gimp.RGB
                    white_color = Gegl.Color.new("rgb(1.0, 1.0, 1.0)")
                    config.set_property("color", white_color)
                    
                    config.set_property("threshold", 10.0)
                    config.set_property("operation", Gimp.ChannelOps.REPLACE)
                    config.set_property("antialias", False)
                    config.set_property("feather", False)
                    config.set_property("feather-radius", 0.0)
                    config.set_property("sample-merged", False)

                    # Run the procedure
                    result = procedure.run(config)
                    if result and result.length() > 0 and result.index(0) == Gimp.PDBStatusType.SUCCESS:
                        logger.info("Successfully created selection via contiguous color method")
                        
                        # Remove the temporary mask layer
                        try:
                            remove_procedure = pdb.lookup_procedure("gimp-image-remove-layer")
                            if remove_procedure:
                                remove_config = remove_procedure.create_config()
                                remove_config.set_property("image", image)
                                remove_config.set_property("layer", layer)
                                remove_procedure.run(remove_config)
                        except Exception as e:
                            logger.debug(f"Could not remove mask layer: {e}")
                        
                        return
                    else:
                        logger.debug("Contiguous color selection failed")
            except Exception as e:
                logger.debug(f"Contiguous color method failed: {e}")
            
            # Clean up: remove the mask layer if we haven't already
            try:
                remove_procedure = pdb.lookup_procedure("gimp-image-remove-layer")
                if remove_procedure:
                    remove_config = remove_procedure.create_config()
                    remove_config.set_property("image", image)
                    remove_config.set_property("layer", layer)
                    remove_procedure.run(remove_config)
            except Exception as e:
                logger.debug(f"Could not remove mask layer: {e}")
            
            # If we get here, all methods failed
            raise RuntimeError("All selection creation methods failed")

        except Exception as e:
            error_msg = f"Failed to create selection from mask: {e}"
            logger.error(error_msg, exc_info=True)
            raise RuntimeError(error_msg) from e
