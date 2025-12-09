"""
GIMP API interaction utilities.

This module provides helper functions for common GIMP operations
like saving layers, creating selections, and loading images.
"""

import os
import array
from gi.repository import Gimp, GObject, Gio, GLib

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
            drawable: GIMP drawable object
            file_path: Path to save the file

        Returns:
            True if successful, False otherwise
        """
        try:
            logger.debug(f"Saving layer to file: {file_path}")
            pdb = GimpBridge._get_pdb()

            # GIMP 3.0 uses 'file-png-export' instead of 'file-png-save'
            procedure = pdb.lookup_procedure("file-png-export")
            if not procedure:
                logger.error("Procedure 'file-png-export' not found in PDB")
                # Try listing available procedures for debugging
                try:
                    all_procedures = pdb.get_procedures()
                    png_procedures = [p.get_name() for p in all_procedures if 'png' in p.get_name().lower()]
                    logger.debug(f"Available PNG procedures: {png_procedures[:20]}")
                except Exception as e:
                    logger.debug(f"Could not list procedures: {e}")
                return False
            
            logger.debug("Found procedure: file-png-export")

            logger.debug("Creating config for file-png-export")
            # Create config with parameters using GIMP 3.0 API
            # file-png-export uses Gio.File (not Gimp.File which doesn't exist)
            config = procedure.create_config()
            
            # Debug: List available properties
            try:
                pspecs = config.list_properties()
                prop_names = [pspec.name for pspec in pspecs]
                logger.debug(f"Available properties for file-png-export: {prop_names}")
            except Exception as e:
                logger.debug(f"Could not list properties: {e}")
            
            config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
            config.set_property("image", image)
            
            # GIMP 3.0 uses Gio.File, not Gimp.File (which doesn't exist)
            gio_file = Gio.File.new_for_path(file_path)
            logger.debug(f"Created Gio.File from path: {file_path}")
            
            config.set_property("file", gio_file)
            
            # file-png-export exports the whole image, not a single layer
            # We need to create a temporary image with just this layer
            temp_image = None
            try:
                # Get drawable dimensions
                width = drawable.get_width()
                height = drawable.get_height()
                
                # Get the drawable's format (GIMP 3.0 uses get_format() instead of get_type())
                # Determine image base type from format or use image's base type
                try:
                    drawable_format = drawable.get_format()
                    logger.debug(f"Drawable format: {drawable_format}")
                    
                    # Try to determine image base type from format
                    format_str = str(drawable_format)
                    if "RGB" in format_str:
                        base_type = Gimp.ImageBaseType.RGB
                    elif "GRAY" in format_str:
                        base_type = Gimp.ImageBaseType.GRAY
                    elif "INDEXED" in format_str:
                        base_type = Gimp.ImageBaseType.INDEXED
                    else:
                        base_type = image.get_base_type()  # Fallback to image's base type
                except AttributeError:
                    # Fallback: use image's base type
                    base_type = image.get_base_type()
                    logger.debug(f"Using image base type: {base_type}")
                
                # Create a temporary image with the same base type
                temp_image = Gimp.Image.new(width, height, base_type)
                
                # Determine layer type based on base type and alpha channel
                try:
                    has_alpha = drawable.has_alpha()
                    logger.debug(f"Drawable has alpha: {has_alpha}")
                    
                    # Determine layer type based on base type and alpha
                    if base_type == Gimp.ImageBaseType.RGB:
                        layer_type = Gimp.ImageType.RGBA_IMAGE if has_alpha else Gimp.ImageType.RGB_IMAGE
                    elif base_type == Gimp.ImageBaseType.GRAY:
                        layer_type = Gimp.ImageType.GRAYA_IMAGE if has_alpha else Gimp.ImageType.GRAY_IMAGE
                    elif base_type == Gimp.ImageBaseType.INDEXED:
                        layer_type = Gimp.ImageType.INDEXEDA_IMAGE if has_alpha else Gimp.ImageType.INDEXED_IMAGE
                    else:
                        layer_type = Gimp.ImageType.RGBA_IMAGE  # Default
                except Exception as e:
                    logger.debug(f"Could not determine layer type: {e}")
                    # Fallback to RGB with alpha
                    layer_type = Gimp.ImageType.RGBA_IMAGE
                
                # Create a new layer in the temp image
                temp_layer = Gimp.Layer.new(
                    temp_image,
                    drawable.get_name() or "Exported Layer",
                    width,
                    height,
                    layer_type,
                    100.0,  # opacity
                    Gimp.LayerMode.NORMAL
                )
                temp_image.insert_layer(temp_layer, None, 0)
                
                # Copy pixel data from original drawable to temp layer
                # In GIMP 3.0, we need to use the drawable's buffer
                try:
                    # Get the drawable's buffer
                    src_buffer = drawable.get_buffer()
                    dest_buffer = temp_layer.get_buffer()
                    
                    # Copy the entire buffer
                    dest_buffer.copy(src_buffer)
                    
                    # Update the layer
                    temp_layer.update(0, 0, width, height)
                    logger.debug("Copied pixel data using buffer copy")
                except Exception as e:
                    logger.debug(f"Could not copy using buffer: {e}")
                    # Fallback: try copy() method
                    try:
                        drawable.copy(temp_layer)
                        temp_layer.update(0, 0, width, height)
                        logger.debug("Copied drawable using copy() method")
                    except Exception as e2:
                        logger.warning(f"Could not copy drawable: {e2}")
                        # Continue anyway - temp image might be empty but export might still work
                
                # Use temp_image for export
                config.set_property("image", temp_image)
                logger.debug(f"Created temporary image {width}x{height} for layer export")
                
            except Exception as e:
                logger.error(f"Could not create temporary image: {e}", exc_info=True)
                if temp_image:
                    try:
                        temp_image.delete()
                    except:
                        pass
                return False
            
            # Set PNG export properties (optional)
            try:
                config.set_property("compression", 0)  # 0-9 compression level
            except Exception as e:
                logger.debug(f"Could not set compression property: {e}")
            try:
                config.set_property("interlaced", False)
            except Exception as e:
                logger.debug(f"Could not set interlaced property: {e}")
            try:
                config.set_property("save-transparent", True)
            except Exception as e:
                logger.debug(f"Could not set save-transparent property: {e}")

            logger.debug("Running file-png-export procedure")
            # Run the procedure
            result = procedure.run(config)
            
            logger.debug(f"Procedure returned result: {result}")
            
            # Clean up temporary image if we created one
            if 'temp_image' in locals() and temp_image:
                try:
                    temp_image.delete()
                    logger.debug("Cleaned up temporary image")
                except Exception as e:
                    logger.debug(f"Could not delete temp image: {e}")
            
            # Check result - in GIMP 3.0, the result is already a PDBStatusType enum
            if result and result.length() > 0:
                # In GIMP 3.0, the result value is already the enum, not wrapped
                status = result.index(0)
                logger.debug(f"Procedure status: {status}")
                
                # Check if it's the SUCCESS enum value
                if status == Gimp.PDBStatusType.SUCCESS:
                    # Verify file was actually created
                    if os.path.exists(file_path):
                        logger.info(f"Successfully saved layer to: {file_path}")
                        return True
                    else:
                        logger.error(f"Procedure returned SUCCESS but file not created: {file_path}")
                        return False
                else:
                    error_msg = f"Procedure returned failure status: {status}"
                    if result.length() > 1:
                        try:
                            error_detail = result.index(1)
                            error_msg += f", Error: {error_detail}"
                        except:
                            pass
                    logger.error(error_msg)
                    return False
            else:
                logger.error("Procedure returned empty result")
                return False

        except Exception as e:
            logger.error(f"Error saving layer to file: {e}", exc_info=True)
            # Clean up temp image on error
            if 'temp_image' in locals() and temp_image:
                try:
                    temp_image.delete()
                except:
                    pass
            return False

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
                config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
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
                # In GIMP 3.0, the result value is already the object
                layer = result.index(0)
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
            layers = loaded_image.list_layers()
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

            # Get the by-color-select procedure
            procedure = pdb.lookup_procedure("gimp-by-color-select")
            if not procedure:
                logger.error("Procedure 'gimp-by-color-select' not found")
                raise RuntimeError("Could not find by-color-select procedure")

            # Create config for by-color-select
            config = procedure.create_config()
            config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
            config.set_property("drawable", layer)
            
            # Create RGB color for white
            white_color = Gimp.RGB()
            white_color.set(1.0, 1.0, 1.0)
            config.set_property("color", white_color)
            
            config.set_property("threshold", 10.0)
            config.set_property("operation", Gimp.ChannelOps.REPLACE)
            config.set_property("antialias", False)
            config.set_property("feather", False)
            config.set_property("feather-radius", 0.0)
            config.set_property("sample-merged", False)

            # Run the procedure
            result = procedure.run(config)
            if not result or result.length() == 0 or result.index(0) != Gimp.PDBStatusType.SUCCESS:
                logger.error("By-color-select procedure failed")

            # Remove the temporary mask layer
            remove_procedure = pdb.lookup_procedure("gimp-image-remove-layer")
            if not remove_procedure:
                logger.error("Procedure 'gimp-image-remove-layer' not found")
                return

            remove_config = remove_procedure.create_config()
            remove_config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
            remove_config.set_property("image", image)
            remove_config.set_property("layer", layer)

            remove_result = remove_procedure.run(remove_config)
            if not remove_result or remove_result.length() == 0 or remove_result.index(0) != Gimp.PDBStatusType.SUCCESS:
                logger.warning("Failed to remove mask layer")

        except Exception as e:
            error_msg = f"Failed to create selection from mask: {e}"
            logger.error(error_msg, exc_info=True)
            raise RuntimeError(error_msg) from e
